"""One call from connect to hang-up: the audio pipeline, the greeting, idle prompts, time limit and the clean-up at the end."""

import asyncio

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frameworks.rtvi import RTVIObserverParams
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app.config import get_settings
from app.log import log
from voice.brain import Brain
from voice.config import deepgram_key, load_voice


def end_call(chat, session_id):
    """Hanging up is a logout: login, open request and history are cleared, then the session row is deleted. obs_* data stays."""
    session = chat.store.one('sessions', {'session_id': session_id})
    if session:
        chat.sessions.logout(session)
        chat.store.delete('sessions', {'session_id': session_id})
    log.session_end(session_id, 'closed')


async def run_call(websocket, chat):
    cfg = load_voice()
    call, lines, key = cfg['call'], cfg['lines'], deepgram_key()
    session_id = (await asyncio.to_thread(chat.sessions.load))['session_id']
    log.step('SESSION', 'voice call started', session=session_id)

    transport = FastAPIWebsocketTransport(websocket=websocket, params=FastAPIWebsocketParams(
        audio_in_enabled=True, audio_out_enabled=True, audio_in_sample_rate=16000, audio_out_sample_rate=24000, serializer=ProtobufFrameSerializer()))
    # mip_opt_out keeps the call audio and text out of Deepgram's model training.
    stt = DeepgramSTTService(api_key=key, mip_opt_out=True, settings=DeepgramSTTService.Settings(
        model=cfg['stt']['model'], language=cfg['stt']['language'], keyterm=cfg['stt']['keyterms'], numerals=True, punctuate=True, smart_format=False, interim_results=True))
    tts = DeepgramTTSService(api_key=key, mip_opt_out=True, settings=DeepgramTTSService.Settings(voice=cfg['tts']['voice']))
    brain = Brain(chat, session_id)
    # Silero VAD and the turn timeout live on the user aggregator (Pipecat 1.x), not on the transport.
    user_turns, _ = LLMContextAggregatorPair(LLMContext(), user_params=LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(params=VADParams(**cfg['vad'])),
        user_turn_strategies=UserTurnStrategies(stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=cfg['stt']['user_speech_timeout'])]),
        # empty_user_turn=None: Pipecat otherwise hands Chat its own "the user may have said something... not recognized" sentence as if the caller said it.
        user_idle_timeout=call['idle_prompt_seconds'], empty_user_turn=None))
    # The panel gets its transcripts from Brain (masked); Pipecat's own transcript messages would carry the raw words.
    worker = PipelineWorker(Pipeline([transport.input(), stt, user_turns, brain, tts, transport.output()]),
                            params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
                            rtvi_observer_params=RTVIObserverParams(user_transcription_enabled=False, user_input_enabled=False, user_llm_enabled=False,
                                                                    bot_output_enabled=False, bot_llm_enabled=False, bot_tts_enabled=False, metrics_enabled=False))
    idle_prompts, failed = 0, False

    async def hang_up(text):
        await brain.say(text)
        await worker.stop_when_done()

    async def time_limit():
        await asyncio.sleep(call['max_seconds'])
        await hang_up(lines['max_goodbye'])

    @worker.rtvi.event_handler('on_client_ready')
    async def greet(rtvi):
        await brain.say(lines['greeting'])

    @user_turns.event_handler('on_user_turn_started')
    async def heard(aggregator, strategy):
        nonlocal idle_prompts
        idle_prompts = 0

    @user_turns.event_handler('on_user_turn_idle')
    async def quiet(aggregator):
        nonlocal idle_prompts
        idle_prompts += 1
        if idle_prompts >= call['idle_prompts_before_hangup']:
            await hang_up(lines['idle_goodbye'])
        else:
            await brain.say(lines['idle_prompt'])

    @worker.event_handler('on_pipeline_error')
    async def broke(worker, frame):
        nonlocal failed
        if not failed:
            failed = True
            await brain.say(get_settings().messages['answers']['retry_later'])

    @transport.event_handler('on_client_disconnected')
    async def left(transport, websocket):
        await worker.cancel()

    limit = asyncio.create_task(time_limit())
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        limit.cancel()
        await asyncio.to_thread(end_call, chat, session_id)
        log.step('SESSION', 'voice call ended', session=session_id)
