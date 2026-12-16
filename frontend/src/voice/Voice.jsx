import { useEffect, useRef } from 'react';
import { Mic, MicOff, PhoneOff } from 'lucide-react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import ui from '../../../config/ui.json';
import { Button, IconButton } from '../components/Button.jsx';
import { Notice } from '../components/Feedback.jsx';
import styles from './Voice.module.css';

const text = ui.voice;

/** The "Talk to Harbourline" button; during a call it becomes the call panel (transcript, status, mute, end call). `call` comes from useVoiceCall. */
export function Voice({ call }) {
  const { phase, active, status, lines, error, micProblem, muted, verified, start, end, toggleMute } = call;
  const log = useRef();
  useEffect(() => { log.current?.scrollTo({ top: log.current.scrollHeight }); }, [lines]);

  if (!active) {
    return <div className={styles.bar}>
      {error && <Notice tone="danger">{error}</Notice>}
      <button type="button" className={styles.talk} onClick={start}>
        <span className={styles.mic}>
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <rect x="9" y="2" width="6" height="12" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v4" />
          </svg>
        </span>
        {text.button}
      </button>
    </div>;
  }

  return <section className={styles.panel} aria-label={text.title}>
    <header className={styles.head}>
      <span className={`${styles.dot} ${styles[status]}`} aria-hidden="true" />
      <p className={styles.status} role="status">{phase === 'connecting' ? text.connecting : muted && status === 'listening' ? text.muted : text[status]}</p>
      {verified && <span className={styles.chip}>{text.verified}</span>}
    </header>
    {(micProblem || error) && <Notice tone="danger">{micProblem || error}</Notice>}
    <div ref={log} className={styles.log} role="log" aria-label={text.transcript}>
      {lines.length
        ? lines.map((line, index) => <div key={index} className={`${styles.line} ${styles[line.who]} ${line.final ? '' : styles.live}`}>
          <strong>{line.who === 'user' ? text.you : text.bot}</strong>
          {/* The bot's lines are the reply as written (a reference number, a statement table); the caller's stay plain text. */}
          {line.who === 'bot'
            ? <div className={styles.written}><Markdown remarkPlugins={[remarkGfm]} components={{ table: props => <div className={styles.tableScroll}><table {...props} /></div> }}>{line.text}</Markdown></div>
            : <p>{line.text}</p>}
        </div>)
        : <p className={styles.empty}>{text.empty}</p>}
    </div>
    <div className={styles.controls}>
      <IconButton icon={muted ? MicOff : Mic} label={muted ? text.unmute : text.mute} aria-pressed={muted} disabled={phase !== 'live' || !!micProblem} onClick={toggleMute} />
      <Button variant="danger" icon={PhoneOff} onClick={end}>{text.end}</Button>
    </div>
  </section>;
}
