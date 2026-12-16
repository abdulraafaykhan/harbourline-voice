import { useEffect, useRef, useState } from 'react';
import { MessageSquareText, Upload } from 'lucide-react';
import ui from '../../../config/ui.json';
import { Button } from '../components/Button.jsx';
import { EmptyState, ErrorState, Notice, Skeleton } from '../components/Feedback.jsx';
import { Composer } from './Composer.jsx';
import { Header } from './Header.jsx';
import { Lightbox } from './Lightbox.jsx';
import { AssistantMessage, Typing, UserMessage } from './Message.jsx';
import { SourcePanel } from './SourcePanel.jsx';
import { useChat } from './useChat.js';
import { Voice } from '../voice/Voice.jsx';
import { useVoiceCall } from '../voice/useVoiceCall.js';
import styles from './ChatPage.module.css';

// The server never says which tool is running; a keyword hint from config gives a plain-language status line.
const statusFor = message => ui.status_hints.find(hint => new RegExp(hint.match, 'i').test(message || ''))?.text || ui.thinking;

export function ChatPage() {
  const chat = useChat(), voice = useVoiceCall();
  const { session, turns, busy, pending, ended, blocked, loadFailed, preview, setPreview, event, send, attach, start, open, retryFile } = chat;
  const [source, setSource] = useState(null), [dragging, setDragging] = useState(false);
  const bottom = useRef(), depth = useRef(0);
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }); }, [turns, busy, pending, ended]);

  const inflight = turns.find(turn => turn.sending && !turn.queued);
  const dropping = {
    onDragEnter: e => { if (e.dataTransfer?.types?.includes('Files')) { depth.current++; setDragging(true); } },
    onDragLeave: () => { depth.current = Math.max(0, depth.current - 1); if (!depth.current) setDragging(false); },
    onDragOver: e => e.preventDefault(),
    onDrop: e => { e.preventDefault(); depth.current = 0; setDragging(false); event('drop'); if (session) attach(Array.from(e.dataTransfer.files)); },
  };

  let body;
  if (!session) {
    body = blocked
      ? <EmptyState icon={MessageSquareText} title={ui.second_tab} action={<Button variant="primary" onClick={() => start(false, true)}>{ui.use_here}</Button>} />
      : loadFailed ? <ErrorState title={ui.load_error} message={loadFailed} onRetry={() => start()} />
      : <div className={styles.loading} aria-busy="true"><Skeleton height={56} radius="var(--radius-lg)" /><Skeleton width="70%" height={56} radius="var(--radius-lg)" /></div>;
  } else if (!turns.length) {
    body = <EmptyState icon={MessageSquareText} title={ui.empty_title}
      action={<div className={styles.suggestions}>{ui.suggestions.map((text, index) => <button key={text} type="button" className={styles.suggestion} onClick={() => { event('suggestion_click', { index }); send(text); }}>{text}</button>)}</div>}>
      {ui.empty_hint}
    </EmptyState>;
  }

  return <div className={styles.page} style={{ '--column-width': `${ui.column_width}px` }} {...dropping}>
    <a className={styles.skip} href="#conversation">{ui.skip}</a>
    <Header session={session} onEvent={event} onNewChat={() => { event('new_chat'); start(true); }} />
    <main id="conversation" className={styles.scroll}>
      <div className={styles.column}>
        {body}
        {session && <div className={styles.log} role="log" aria-label={ui.chat}>
          {turns.map((turn, index) => <div className={styles.turn} key={turn.id}>
            <UserMessage turn={turn} onOpen={open} onFileRetry={retryFile} onRetry={() => { event('retry'); send(turn.message, turn.attachments, turn, turn.action); }} />
            {turn.response && <AssistantMessage turn={turn} latest={!turns.slice(index + 1).some(item => item.response)} chosen={turns[index + 1]?.message}
              onEvent={event} onOption={send} onAction={action => send(action.label, [], null, action.id)} onSource={(item, n) => { event('source_open', { n }); setSource({ item, n }); }} />}
          </div>)}
        </div>}
        {busy && <Typing status={inflight ? statusFor(inflight.message) : ui.thinking} />}
        {ended && <Notice tone="warning" action={<Button size="sm" variant="primary" onClick={() => { event('new_chat'); start(true); }}>{ui.new_chat_cta}</Button>}>{ended}</Notice>}
        <div ref={bottom} />
      </div>
    </main>
    <Voice call={voice} />
    <Composer chat={chat} locked={voice.active} />
    <SourcePanel source={source} onClose={() => setSource(null)} />
    <Lightbox card={preview} onClose={() => { event('preview_close'); setPreview(null); }} />
    {dragging && <div className={styles.drop} aria-hidden="true"><Upload size={28} /><span>{ui.drop}</span></div>}
  </div>;
}
