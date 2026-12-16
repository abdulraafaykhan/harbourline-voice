import { useEffect, useRef, useState } from 'react';
import ui from '../../../config/ui.json';

// What the caller sees for each kind of microphone failure the browser library reports (DeviceError.type).
const MIC_PROBLEMS = { permissions: ui.voice.mic_blocked, 'not-found': ui.voice.mic_missing, 'in-use': ui.voice.mic_busy };

/**
 * One voice call: connects the microphone to the voice server and keeps what the panel shows
 * (transcript, status, mute, sign-in state). The call libraries load only when a call starts.
 */
export function useVoiceCall() {
  const [phase, setPhase] = useState('idle'); // idle | connecting | live
  const [lines, setLines] = useState([]), [error, setError] = useState('');
  const [botSpeaking, setBotSpeaking] = useState(false), [thinking, setThinking] = useState(false), [hearing, setHearing] = useState(false);
  const [muted, setMuted] = useState(false), [verified, setVerified] = useState(false), [micProblem, setMicProblem] = useState('');
  const client = useRef(null), holdTimer = useRef(null);

  // The server sends already-masked text: the live line of the caller is replaced until the turn is final.
  function onServerMessage(data) {
    if (data.kind === 'thinking') setThinking(data.on);
    else if (data.kind === 'auth') setVerified(data.state === 'VERIFIED');
    else if (data.kind === 'user' || data.kind === 'bot') {
      setLines(old => {
        const live = old.length && old[old.length - 1].who === 'user' && !old[old.length - 1].final;
        const line = { who: data.kind, text: data.text, final: data.kind === 'bot' || data.final };
        return data.kind === 'user' && live ? [...old.slice(0, -1), line] : [...old, line];
      });
    }
  }

  function reset() {
    client.current = null;
    clearTimeout(holdTimer.current);
    setPhase('idle'); setBotSpeaking(false); setThinking(false); setHearing(false); setMuted(false); setVerified(false); setMicProblem('');
  }

  async function start() {
    if (phase !== 'idle') return;
    setPhase('connecting'); setLines([]); setError(''); setMicProblem('');
    try {
      const [{ PipecatClient }, { WebSocketTransport, ProtobufFrameSerializer, WavMediaManager }] = await Promise.all([import('@pipecat-ai/client-js'), import('@pipecat-ai/websocket-transport')]);
      // The microphone is captured with plain getUserMedia (WavMediaManager), not through Daily, which failed silently here.
      // Both mic rates must be 16000: the transport tags every frame with its own rate. WavMediaManager's player is fixed at 24000, the server's output rate.
      const media = new WavMediaManager(512, 16000);
      // The player starts the moment audio arrives and stops its stream whenever its queue runs dry, and the speech arrives in bursts, so
      // it sounds broken. Hold the start of each reply back for a short head start, then play what has arrived; later packets go straight in.
      const play = media.bufferBotAudio.bind(media), interrupt = media.interruptBotAudio.bind(media);
      let held = [], playingUntil = 0;
      media.bufferBotAudio = (data, id) => {
        const ms = data.byteLength / 2 / 24; // 16-bit samples at 24 kHz
        if (Date.now() < playingUntil) { playingUntil += ms; return play(data, id); }
        held.push([data, id]);
        holdTimer.current ??= setTimeout(() => {
          holdTimer.current = null;
          playingUntil = Date.now() + held.reduce((total, [chunk]) => total + chunk.byteLength / 2 / 24, 0);
          held.splice(0).forEach(([chunk, track]) => play(chunk, track));
        }, ui.voice.head_start_ms);
      };
      // An interruption drops the held speech too.
      media.interruptBotAudio = () => { clearTimeout(holdTimer.current); holdTimer.current = null; held = []; playingUntil = 0; return interrupt(); };
      const pc = new PipecatClient({
        transport: new WebSocketTransport({ serializer: new ProtobufFrameSerializer(), recorderSampleRate: 16000, mediaManager: media }),
        enableMic: true,
        enableCam: false,
        callbacks: {
          onBotReady: () => setPhase('live'),
          onServerMessage,
          onBotStartedSpeaking: () => setBotSpeaking(true),
          onBotStoppedSpeaking: () => setBotSpeaking(false),
          // "Hearing you" shows the moment the server detects speech, so a dead microphone is obvious.
          onUserStartedSpeaking: () => setHearing(true),
          onUserStoppedSpeaking: () => setHearing(false),
          onMicUpdated: mic => console.info('voice microphone:', mic?.label || mic),
          // A blocked or missing microphone does not stop the call, so it is shown in the panel instead of failing silently.
          onDeviceError: err => { console.error('voice device error', err); setMicProblem(MIC_PROBLEMS[err?.type] || ui.voice.mic_failed); },
          onDisconnected: () => { if (client.current === pc) { setError(ui.voice.error_dropped); reset(); } },
          onError: () => setError(ui.voice.error_connect),
        },
      });
      client.current = pc;
      await pc.connect({ wsUrl: `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.hostname}:${ui.voice_port}/ws` });
    } catch (err) {
      console.error('voice call failed to start', err);
      setError(/permission|notallowed|denied/i.test(`${err?.name} ${err?.message}`) ? ui.voice.error_mic : ui.voice.error_connect);
      client.current?.disconnect().catch(() => {});
      reset();
    }
  }

  async function end() {
    const pc = client.current;
    reset();
    setError('');
    await pc?.disconnect().catch(() => {});
  }

  function toggleMute() {
    client.current?.enableMic(muted);
    setMuted(!muted);
  }

  // Leaving the page ends the call, so the server logs the caller out.
  useEffect(() => { window.addEventListener('pagehide', end); return () => { window.removeEventListener('pagehide', end); end(); }; }, []);

  const status = botSpeaking ? 'speaking' : micProblem ? 'no_mic' : hearing ? 'hearing' : thinking ? 'thinking' : 'listening';
  return { phase, active: phase !== 'idle', status, lines, error, micProblem, muted, verified, start, end, toggleMute };
}
