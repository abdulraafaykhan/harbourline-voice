"""The words a caller hears: the verified chat reply rewritten for speaking, checked against the original, with a code-only fallback."""

import calendar
import re
from decimal import Decimal

from groq import Groq
from num2words import num2words

from app.breaker import failure_status, retry_after
from app.config import get_settings
from app.llm import QuotaGuard
from app.log import log, mask_text
from app.usage import meter, session_context
from voice.config import load_voice

MONTHS = {name.lower(): number for number, name in enumerate(calendar.month_name) if name}
MONTHS |= {name.lower(): number for number, name in enumerate(calendar.month_abbr) if name}
MONTH = '(' + '|'.join(sorted(MONTHS, key=len, reverse=True)) + r')\.?'
# Each pattern turns a written date into (year, month, day); None where the text does not say.
DATES = [
    (re.compile(r'\b(\d{4})-(\d{1,2})-(\d{1,2})\b'), lambda m: (int(m[1]), int(m[2]), int(m[3]))),
    (re.compile(r'\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b'), lambda m: (int(m[3]), int(m[2]), int(m[1]))),
    (re.compile(rf'\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH}(?:,?\s+(\d{{4}}))?\b', re.I), lambda m: (int(m[3]) if m[3] else None, MONTHS[m[2].lower()], int(m[1]))),
    (re.compile(rf'\b{MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b', re.I), lambda m: (int(m[3]) if m[3] else None, MONTHS[m[1].lower()], int(m[2]))),
    (re.compile(rf'\b{MONTH}\s+(\d{{4}})\b', re.I), lambda m: (int(m[2]), MONTHS[m[1].lower()], None)),
]


def facts(text):
    """The numbers (as Decimals) and dates in a text. Commas and spaced-out digit groups do not change a number."""
    text = re.sub(r'(?<=\d),(?=\d)', '', text)
    text = re.sub(r'(?<=\b\d) (?=\d\b)', '', text)
    dates = []
    for pattern, build in DATES:
        dates += [build(found) for found in pattern.finditer(text)]
        text = pattern.sub(' ', text)
    return {Decimal(number) for number in re.findall(r'\d+(?:\.\d+)?', text)}, dates


def check_spoken(spoken, original):
    """True when every number and date in the spoken text is in the original. A reworded sentence passes, a changed number fails."""
    numbers, dates = facts(original)
    spoken_numbers, spoken_dates = facts(spoken)
    same = lambda a, b: all(x is None or y is None or x == y for x, y in zip(a, b))
    return spoken_numbers <= numbers and all(any(same(date, known) for known in dates) for date in spoken_dates)


CITATION = re.compile(r'\[(?:SOURCE\s*)?\d+\]|【\d+】')


def tidy(text):
    """Markdown and symbols out, amounts, percents and dates in words a voice reads well."""
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)
    text = re.sub(r'\*{4}(\d{2,4})', r'ending \1', text)
    text = re.sub(r'\*|__|`', '', text)
    text = re.sub(r'(?m)^\s*(?:#+|>|[-•])\s+', '', text)
    text = re.sub(r'(?m)([^.!?:\s])[ \t]*$', r'\1.', text)
    text = re.sub(r'\b(\d{4})-(\d{2})-(\d{2})\b', lambda m: f'{int(m[3])} {calendar.month_name[int(m[2])]} {m[1]}' if 1 <= int(m[2]) <= 12 else m[0], text)
    text = re.sub(r'₹\s*(\d[\d,]*(?:\.\d+)?)', lambda m: m[1].removesuffix('.00') + ' rupees', text)
    text = text.replace('&', ' and ').replace('—', ', ').replace('–', ', ')
    text = re.sub(r'\s*%', ' percent', text)
    return ' '.join(text.split())


def clean_for_speech(text, rows, lines):
    """Code-only spoken version. A statement table is cut to `rows` transactions; the rest come back so the caller can ask for more."""
    text = CITATION.sub('', text)
    kept, table = [], []
    for line in text.splitlines():
        if not line.strip().startswith('|'):
            kept.append(line)
            continue
        if not table:
            kept.append('\x00')
        table.append([cell.strip() for cell in line.strip().strip('|').split('|')])
    separator = [set(''.join(cells)) <= set('-: ') for cells in table]
    # A header row is the one just above a separator row; both are dropped.
    body = [cells for i, cells in enumerate(table) if not separator[i] and not (i + 1 < len(table) and separator[i + 1])]
    sentences = [f'{c[0]}, a {c[2].lower()} of {c[3]}, {c[1]}.' if len(c) == 4 and c[2].lower() in ('credit', 'debit') else ', '.join(c) + '.' for c in body]
    shown, rest = sentences[:rows], [tidy(sentence) for sentence in sentences[rows:]]
    offer = lines['more_offer'].format(count=len(rest)) if rest else ''
    return tidy('\n'.join(kept).replace('\x00', ' '.join([*shown, offer]))), rest


def amounts_to_words(text):
    """Optional (speak.amounts_as_words): '1,25,000 rupees' becomes 'one lakh, twenty-five thousand rupees', in Indian grouping."""
    return re.sub(r'(\d[\d,]*(?:\.\d+)?) rupees', lambda m: num2words(Decimal(m[1].replace(',', '')), lang='en_IN') + ' rupees', text)


def ask_groq(system, user, health):
    """One small Groq call. None when the model is cooling, over quota or failing, so the caller uses the code-cleaned text."""
    cfg = load_voice()['speak']
    model = cfg['model']
    tokens = (len(system) + len(user)) // 4 + cfg['max_output_tokens']
    busy = health.refusal(model, tokens)
    if busy:
        log.step('LLM', 'spoken rewrite skipped', model=model, why=busy)
        return None
    health.reserve(model, tokens)
    try:
        QuotaGuard().reserve('llm')
        with log.span('LLM', 'spoken rewrite', model=model, type='llm_attempt'):
            client = Groq(api_key=get_settings().secrets.groq_api_key.get_secret_value(), timeout=cfg['timeout_seconds'], max_retries=0)
            answer = client.chat.completions.create(model=model.removeprefix('groq/'), temperature=cfg['temperature'], max_tokens=cfg['max_output_tokens'],
                                                    extra_body={'reasoning_effort': cfg['reasoning_effort']}, messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
            used = answer.usage
            counted = meter.add(session_context.get(), model, 'llm', used.prompt_tokens, used.completion_tokens)
            log.step('LLM', 'token usage', model=model, **counted)
    except Exception as exc:
        health.failed(model, failure_status(exc), retry_after(exc))
        log.step('LLM', 'spoken rewrite failed', model=model, error=type(exc).__name__)
        return None
    health.succeeded(model)
    return (answer.choices[0].message.content or '').strip() or None


def make_spoken(result, health):
    """What to say for one chat result, the transactions left over when a statement was cut short, and the written version for the call panel."""
    cfg, lines = load_voice()['speak'], load_voice()['lines']
    reply, options = result['reply'], result.get('options') or []
    titles = list(dict.fromkeys(item['doc_title'] for item in result.get('citations') or [] if item.get('doc_title')))
    plain, rest = clean_for_speech(reply, cfg['statement_rows'], lines)
    choice = ', '.join(options[:-1]) + lines['options_join'] + options[-1] if len(options) > 1 else ''.join(options)
    # The panel shows the reply as written (a reference like CB-2612-7101, a statement as a table), so it can be copied or screenshotted. Only the voice gets the reworded text.
    written, was_table = [], False
    for line in CITATION.sub('', reply).splitlines():
        is_table = line.strip().startswith('|')
        if written and is_table != was_table:
            written.append('')              # Markdown needs a blank line to end a table; otherwise the line after it becomes a table row
        written.append(line)
        was_table = is_table
    shown = '\n\n'.join(part for part in ('\n'.join(written), lines['source'].format(title=titles[0]) if titles else '', lines['options'].format(options=choice) if choice else '', lines['handoff_offer'] if result.get('actions') else '') if part)
    spoken = None
    # A short reply with no digits (a greeting, a login prompt) is only cleaned by code: no model call, no delay.
    if len(reply) > cfg['skip_chars'] or re.search(r'\d', reply):
        question = 'Reply:\n' + plain + (f'\n\nOptions: {choice}' if choice else '') + (f'\n\nSource: {titles[0]}' if titles else '')
        spoken = ask_groq(get_settings().prompts['voice_speak'], mask_text(question), health)
        # The model may reword, but never change a fact: every number and date must be in the reply (or in what code added).
        if spoken and not check_spoken(spoken, f'{reply} {" ".join(options)} {" ".join(titles)} {len(rest)}'):
            log.step('VERIFY', 'spoken text rejected', why='a number or date differs from the reply, so the code-cleaned reply is used')
            spoken = None
    if spoken is None:
        spoken = ' '.join(part for part in (plain, lines['source'].format(title=titles[0]) if titles else '', lines['options'].format(options=choice) if choice else '') if part)
    if result.get('actions'):
        spoken += ' ' + lines['handoff_offer']
    return (amounts_to_words(spoken) if cfg['amounts_as_words'] else spoken), rest, shown
