"""The call's brain: takes each finished caller turn, runs the existing Chat.turn in a worker thread and speaks the verified reply."""

import asyncio
import random
import re

import numpy as np
from pipecat.frames.frames import (BotStartedSpeakingFrame, BotStoppedSpeakingFrame, CancelFrame, EndFrame, InputAudioRawFrame, InterimTranscriptionFrame,
                                   InterruptionFrame, LLMContextFrame, StartFrame, TranscriptionFrame, TTSSpeakFrame)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame

from app.config import get_settings
from app.log import log, mask_text
from app.usage import token_scope
from voice.config import load_voice
from voice.speak import clean_for_speech, make_spoken

DIGIT_WORDS = {'zero': '0', 'oh': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'}
ITEM = r'(?:(?:double|triple)\s+)?(?:' + '|'.join(DIGIT_WORDS) + r')'
SPOKEN_DIGITS = re.compile(rf'\b{ITEM}(?:[\s,-]+{ITEM})+\b', re.I)
NUMBER_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
# "nine zeros", "9 times 0": how callers shorten the long runs of zeros in the demo numbers. A digit straight after them ("... 1") is kept.
ZERO_RUN = re.compile(rf'\b(\d{{1,2}}|{"|".join(NUMBER_WORDS)})\s+(?:zeros|times\s+(?:zero|0))\b(?:\s+(\d|{"|".join(DIGIT_WORDS)})\b)?', re.I)


def clean_transcript(text):
    """What Chat should see: spoken digit words become digits, known mishearings are corrected (stt.corrections), stray punctuation goes, and a bare command is matched exactly."""
    def digits(run):
        parts = re.findall(rf'\b(?:(double|triple)\s+)?({"|".join(DIGIT_WORDS)})\b', run[0], re.I)
        return ''.join(DIGIT_WORDS[word.lower()] * {'': 1, 'double': 2, 'triple': 3}[times.lower()] for times, word in parts)
    def zeros(run):
        count = int(run[1]) if run[1].isdigit() else NUMBER_WORDS[run[1].lower()]
        return '0' * count + DIGIT_WORDS.get((run[2] or '').lower(), run[2] or '')
    text = SPOKEN_DIGITS.sub(digits, ZERO_RUN.sub(zeros, text))
    # Speech-to-text spells and phrases things its own way (checkbook, "hi there"); Chat's router only knows the bank's wording.
    for fix in load_voice()['stt']['corrections']:
        text = re.sub(fix['find'], fix['replace'], text, flags=re.I)
    text = re.sub(r'(?<=\d)[,.]\s+(?=\d)', ' ', text).strip().strip('.,!;:').strip()
    commands = {word for words in get_settings().conversation['commands'].values() for word in words}
    bare = re.sub(r'[^\w\s]', '', text).lower().strip()
    return bare if bare in commands else text


def number_done(text, expect):
    """True when the text holds a whole number: expect is 'mobile' (10 digits), 'account' (12), 'otp' (6) or 'both' (either of the first two)."""
    digits = re.sub(r'\D', '', text)
    if re.search(r'account', text, re.I):
        expect = 'account'
    return {'otp': len(digits) >= 6, 'mobile': len(digits) >= 10, 'account': len(digits) >= 12, 'both': len(digits) >= 12 or (len(digits) >= 10 and digits[0] in '6789')}[expect]


def join_digits(text, expect):
    """Speech-to-text writes digits it hears one by one ("1 2 3 4 5 6"); Chat only reads a number or code written without gaps. A code is sent as just its digits."""
    text = re.sub(r'(?<=\d)[\s,.-]+(?=\d)', '', text)
    return re.sub(r'\D', '', text) if expect == 'otp' else text


def confirm_allowed(text, awaiting_confirm, summary_heard):
    """A "confirm" only counts once the caller has heard the whole summary; before that it is not passed to Chat."""
    word = re.sub(r'[^\w\s]', '', text).lower().strip()
    return not (awaiting_confirm and not summary_heard and word in get_settings().conversation['commands']['confirm'])


def state_of(store, session_id):
    """The parts of a session a caller would notice changing: login, open request and last submitted reference."""
    row = store.one('sessions', {'session_id': session_id}) or {}
    return {'auth': (row.get('auth') or {}).get('state'), 'flow': (row.get('active_flow') or {}).get('flow'), 'ref': (row.get('last_submission') or {}).get('ref_no')}


def outcome_line(before, after):
    """A short spoken line when a turn changed something the caller cares about. None for an ordinary turn."""
    lines = load_voice()['lines']['outcome']
    if after['ref'] and after['ref'] != before['ref']:
        return lines['submitted'].format(ref=after['ref'])
    if before['auth'] != 'VERIFIED' and after['auth'] == 'VERIFIED':
        return lines['verified']
    if before['auth'] == 'VERIFIED' and after['auth'] != 'VERIFIED':
        return lines['logged_out']
    return lines['cancelled'] if before['flow'] and not after['flow'] else None


class Brain(FrameProcessor):
    """Sits where an LLM normally sits in the pipeline. Turns run one at a time, in the order the caller spoke them."""

    def __init__(self, chat, session_id):
        super().__init__()
        self.chat, self.sid, self.cfg = chat, session_id, load_voice()
        self.queue = asyncio.Queue()
        self.quiet = asyncio.Event()        # set while the bot is not speaking
        self.quiet.set()
        self.turns = None
        self.expect = ''                    # what Chat is waiting for: 'mobile', 'account', 'both' or 'otp' (a code)
        self.awaiting_confirm = self.summary_heard = self.summary_sent = self.awaiting_otp = False
        self.summary_text, self.rest = '', []
        self.audio_frames = self.peak = 0

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.turns = self.create_task(self.run_turns())
        elif isinstance(frame, LLMContextFrame):
            # The user aggregator hands over the finished turn here; the context is emptied so no transcript piles up.
            text = clean_transcript(str(frame.context.messages[-1]['content']))
            frame.context.set_messages([])
            await self.show('user', text, final=True)
            self.queue.put_nowait(text)
            return
        elif isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            await self.show('user', frame.text, final=False)
        elif isinstance(frame, InputAudioRawFrame):
            self.audio_frames += 1
            self.peak = max(self.peak, int(np.abs(np.frombuffer(frame.audio, dtype=np.int16)).max(initial=0)))
            if self.audio_frames == 150:
                # A few seconds in: is the caller's microphone getting through, and how loud is it (32768 is the maximum)?
                log.step('API', 'caller audio check', frames=self.audio_frames, peak=self.peak, rate=frame.sample_rate)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self.quiet.clear()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.quiet.set()
            self.summary_heard = self.summary_heard or self.summary_sent
        elif isinstance(frame, InterruptionFrame):
            # A summary cut off by the caller was not heard in full.
            self.quiet.set()
            self.summary_sent = False
        elif isinstance(frame, (EndFrame, CancelFrame)) and self.turns:
            await self.cancel_task(self.turns)
        await self.push_frame(frame, direction)

    async def show(self, kind, text='', **extra):
        """A message for the call panel. Mobile and account numbers are masked like the chat history; the demo code is shown as spoken."""
        text = mask_text(text)
        await self.push_frame(RTVIServerMessageFrame(data={'kind': kind, 'text': text, **extra}))

    async def say(self, text, shown=None):
        """Speaks `text`. The panel shows `shown` (the written reply) when there is one, otherwise the same words."""
        await self.show('bot', shown or text)
        await self.push_frame(TTSSpeakFrame(text, append_to_context=False))

    async def filler(self):
        await asyncio.sleep(self.cfg['call']['filler_after_seconds'])
        self.quiet.clear()
        await self.say(random.choice(self.cfg['lines']['fillers']))

    def chat_turn(self, text):
        """One whole turn off the audio loop: Chat.turn, then the spoken version. Runs in a worker thread."""
        with token_scope(self.sid, self.chat.store), log.request('voice/chat'):
            before = state_of(self.chat.store, self.sid)
            result = self.chat.turn(text, session_id=self.sid)
            after = state_of(self.chat.store, self.sid)
            confirming = (result.get('flow') or {}).get('status') == 'AWAITING_CONFIRM'
            # A reply nobody will hear (the caller already spoke again) is not worth a model call, except a summary to confirm.
            if not self.queue.empty() and not confirming:
                return result, before, after, None, [], None
            return (result, before, after, *make_spoken(result, self.chat.runner.health))

    async def run_turns(self):
        call, lines = self.cfg['call'], self.cfg['lines']
        while True:
            text = await self.queue.get()
            # While Chat waits for a mobile number, account number or code, the pieces the caller says with pauses are joined: half a number is never sent.
            only_number = lambda piece: self.expect and re.search(r'\d', piece) and all(word.lower() in call['number_words'] for word in re.findall(r'[A-Za-z]+', piece))
            numberish = only_number(text)
            while numberish and not number_done(text, self.expect):
                try:
                    piece = await asyncio.wait_for(self.queue.get(), call['digit_wait_seconds'])
                except asyncio.TimeoutError:
                    await self.say(lines['digits_short'].format(count=len(re.findall(r'\d', text))))
                    text = ''
                    break
                if re.search(r'\d', piece):
                    text += ' ' + piece
                else:
                    text = piece    # something else was said, so the half number is dropped
                    break
            if not text:
                continue
            if only_number(text):
                text = join_digits(text, self.expect)
            word = re.sub(r'[^\w\s]', '', text).lower().strip()
            if self.rest and word in call['more_words'] and not self.awaiting_confirm:
                # The next transactions of a statement already on screen, no Chat turn needed.
                batch, self.rest = self.rest[:self.cfg['speak']['statement_rows']], self.rest[self.cfg['speak']['statement_rows']:]
                await self.say(' '.join([*batch, lines['more_offer'].format(count=len(self.rest)) if self.rest else lines['more_done']]), lines['more_shown'].format(count=len(batch)))
                continue
            if not confirm_allowed(text, self.awaiting_confirm, self.summary_heard):
                await self.say(lines['confirm_again'] + ' ' + self.summary_text)
                self.summary_sent, self.summary_heard = True, False
                continue
            self.rest = []
            await self.show('thinking', on=True)
            filler = self.create_task(self.filler())
            try:
                result, before, after, spoken, rest, shown = await asyncio.to_thread(self.chat_turn, text)
            except Exception as exc:
                log.step('API', 'voice turn failed', error=type(exc).__name__, level='ERROR')
                result, before, after, spoken, rest, shown = None, None, None, get_settings().messages['answers']['retry_later'], [], None
            played = filler.done()
            await self.cancel_task(filler)
            await self.show('thinking', on=False)
            if played:
                # Let the filler finish before the answer starts, so the summary check below knows which audio ended.
                try:
                    await asyncio.wait_for(self.quiet.wait(), 5)
                except asyncio.TimeoutError:
                    pass
            if result:
                messages = get_settings().messages['auth']
                self.awaiting_confirm = (result.get('flow') or {}).get('status') == 'AWAITING_CONFIRM'
                self.awaiting_otp = result['state'] == 'AWAITING_OTP'
                self.expect = 'otp' if self.awaiting_otp else 'both' if messages['need_both'] in result['reply'] else 'mobile' if messages['need_mobile'] in result['reply'] else 'account' if messages['need_account'] in result['reply'] else ''
                await self.show('auth', state=result['state'])
                self.rest = rest
                if self.awaiting_confirm:
                    self.summary_text = spoken or ''
            if result and not self.queue.empty():
                # The caller spoke again while this turn ran: the turn is not cut off, but only a short line is spoken if it changed something.
                line = outcome_line(before, after)
                if line:
                    await self.say(line)
                continue
            await self.say(spoken, shown)
            if result and self.awaiting_confirm:
                self.summary_sent, self.summary_heard = True, False
