import { useEffect, useRef } from 'react';
import { Paperclip, SendHorizontal } from 'lucide-react';
import ui from '../../../config/ui.json';
import { IconButton } from '../components/Button.jsx';
import { Notice } from '../components/Feedback.jsx';
import { Input } from '../components/Form.jsx';
import { AttachmentCards } from './Attachments.jsx';
import styles from './Composer.module.css';

/**
 * Sticky input bar. It is never locked while the assistant is thinking: messages queue instead.
 * It is disabled only after the server has ended the chat.
 */
export function Composer({ chat, locked = false }) {
  const { session, text, setText, pending, error, blocked, ended, limits, event, send, attach, remove, open, retryFile, start } = chat;
  const picker = useRef(), field = useRef();
  const waiting = pending.some(card => !['Ready', 'Partial'].includes(card.status));
  useEffect(() => {
    // Grow with the text; max-height in CSS caps it and the field scrolls beyond that.
    const element = field.current;
    if (element) { element.style.height = 'auto'; element.style.height = `${element.scrollHeight}px`; }
  }, [text]);
  const canSend = !ended && !locked && !!session && (!!text.trim() || !!pending.length);

  return <footer className={styles.composer}>
    {error && session && <Notice tone="danger" action={blocked && <button type="button" className={styles.linkButton} onClick={() => start(false, true)}>{ui.use_here}</button>}>{error}</Notice>}
    {session?.auth_state === 'AWAITING_OTP' && <p className={styles.hint}>{ui.otp_note}</p>}
    {!!session?.attachments?.length && <details className={styles.files} onToggle={e => event('files_toggle', { open: e.currentTarget.open })}>
      <summary>{ui.files} ({session.attachments.length})</summary>
      <ul>{session.attachments.map(card => <li key={card.id}>
        <button type="button" onClick={() => open(card)}>{card.name} · {card.status}</button>
        <button type="button" onClick={() => remove(card)} aria-label={`${ui.delete} ${card.name}`}>{ui.delete}</button>
      </li>)}</ul>
    </details>}
    <AttachmentCards cards={pending} removable onOpen={open} onRemove={remove} onRetry={retryFile} />
    {waiting && <p role="status" className={styles.hint}>{pending.some(card => card.kind === 'image') ? ui.reading_image : ui.processing}</p>}
    <form className={styles.form} onSubmit={event_ => { event_.preventDefault(); send(); }}>
      <input ref={picker} type="file" multiple accept={limits?.allowed_extensions.map(ext => `.${ext}`).join(',')} hidden onChange={e => { attach(Array.from(e.target.files)); e.target.value = ''; }} />
      <IconButton icon={Paperclip} label={ui.attach} disabled={ended || locked || !session} onClick={() => { event('attach_click'); picker.current.click(); }} />
      <Input ref={field} multiline hideLabel label={ui.placeholder} className={styles.field} rows={1} placeholder={ended ? ui.ended_placeholder : locked ? ui.voice.locked : ui.placeholder} value={text} disabled={ended || locked || !session}
        onFocus={() => event('input_focus')} onChange={e => setText(e.target.value)}
        onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(); } }} />
      <IconButton type="submit" icon={SendHorizontal} label={ui.send} variant="primary" disabled={!canSend} />
    </form>
  </footer>;
}
