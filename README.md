<div align="center">

# 🤖 EmbbebedInterface

**Interface Conversacional por Voz com IA para Robótica Educacional Embarcada (PIBITI / UnB)**

[![Python](https://img.shields.io/badge/Python-3.10%2B%20(3.11)-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![STT](https://img.shields.io/badge/STT-Faster--Whisper%20(int8)-006A4E)](https://github.com/SYSTRAN/faster-whisper)
[![LLM](https://img.shields.io/badge/LLM-Groq%20%7C%20Gemini%20%7C%20Ollama-1B365D)](https://console.groq.com/)
[![TTS](https://img.shields.io/badge/TTS-Edge--TTS%20%7C%20Kokoro-6D28D9)](https://github.com/hexgrad/kokoro)
[![Hardware](https://img.shields.io/badge/Hardware-ESP32%20%2B%20ReSpeaker%20Lite-E7352C?logo=espressif&logoColor=white)](https://www.espressif.com/)
[![Tests](https://img.shields.io/badge/Testes-15%20passing-16A34A)](#testes-automatizados)
[![License: MIT](https://img.shields.io/badge/Licen%C3%A7a-MIT-yellow.svg)](LICENSE)

</div>

---

## 📖 Sobre o Projeto

O **EmbbebedInterface** desenvolve o núcleo de comunicação por voz de um robô educacional voltado ao ensino de Ciência, Tecnologia, Engenharia e Matemática (STEM), no âmbito do programa **PIBITI — Universidade de Brasília (UnB)**.

O sistema transforma a fala do estudante em texto (**STT**), consulta informações atualizadas na internet apenas quando necessário (**RAG leve**), gera uma resposta curta e didática com um Modelo de Linguagem (**LLM**) e sintetiza uma voz natural em Português brasileiro (**TTS**) já padronizada em **WAV PCM 16-bit mono a 24 kHz na memória RAM** — pronta para transmissão sem fio via WebSocket ao microcontrolador **ESP32**.

---

## 🧠 Arquitetura do Pipeline (Ponta a Ponta)

Todo o processamento ocorre de forma assíncrona e em memória RAM (sem gravações temporárias obrigatórias em disco), através do motor unificado `VoiceOrchestrator.process_audio_bytes()`:

```mermaid
flowchart LR
    A["Microfone 16 kHz / ESP32"] --> B["STT: Faster-Whisper (base, int8, pt)"]
    B -->|"Sem fala (VAD)"| Z["Encerra turno sem gastar API"]
    B -->|"Fala detectada"| C{"Roteador Web (--web auto)"}
    C -->|"Pergunta atual"| D["Busca DDGS (timeout 2s, 400 chars)"]
    C -->|"Pergunta geral"| E["LLM: Groq / Gemini / Ollama"]
    D --> E
    E -->|"FallbackLLM (se falhar)"| F["Sanitizacao + TTS (Edge-TTS / Kokoro)"]
    F --> G["PyAV AudioResampler -> WAV 24 kHz RAM"]
    G --> H["PyAudio / ESP32 + logs/metrics.csv"]
```

### Principais Características

- **Arquitetura modular sem duplicação:** configurações centralizadas em `pipeline/config.py`, utilitários de áudio em `pipeline/audio.py` e motor assíncrono único em `pipeline/PipeEnd2End/engine.py`.
- **Pronto para o ESP32 (Mês 4+):** entrada nativa em **16 kHz** (formato do Whisper) e saída padronizada em **WAV PCM 16-bit mono 24 kHz** diretamente em RAM via `process_audio_bytes(wav_bytes)`.
- **Busca web inteligente (`--web auto`):** consulta o DuckDuckGo (`ddgs`) apenas quando a pergunta indica dados atuais (*"hoje"*, *"último"*, *"preço"*, *"2026"*), economizando até `2 s` em perguntas comuns e degradando com segurança caso falte internet.
- **Baixa latência:** `Faster-Whisper base (int8)` com idioma fixo `pt` (`~0,55 s`) + `AsyncGroq` com `reasoning_effort="none"` (`~0,54 s` em benchmark) + respostas pedagógicas curtas (até 2 frases / `max_tokens=90`).
- **Tolerância a falhas:** `FallbackLLM` automático entre provedores configurados, limpeza de emojis/Markdown antes da fala (`sanitize_for_tts`), fechamento garantido do microfone (`try/finally`) e reprodução multiplataforma com `PyAudio`.
- **Telemetria de experimentos:** modo contínuo (`--loop`) e registro automático de latências por estágio em `logs/metrics.csv` (`--metrics`).

---

## 📁 Estrutura do Repositório

```text
EmbbebedInterface/
├── .env.example                           # Modelo seguro de chaves de API (copie para .env)
├── .vscode/settings.json                  # Integração automática do VS Code com o .venv
├── requirements.txt                       # 8 dependências principais + opcionais documentadas
├── pipeline/
│   ├── config.py                          # PipelineConfig, prompt pedagógico e leitura do .env
│   ├── audio.py                           # Captura 16 kHz, PyAV MP3->WAV 24 kHz, PyAudio e sanitização
│   ├── SpeechToText/
│   │   ├── gravarAudio.py                 # CLI auxiliar de gravação pelo microfone
│   │   └── stt.py                         # Classe WhisperSTT (síncrona e assíncrona em RAM)
│   ├── LLM/
│   │   ├── base.py                        # Contrato LLMProvider, build_user_message e FallbackLLM
│   │   ├── web_search.py                  # Roteador needs_web_search() e WebSearcher (DDGS)
│   │   ├── LlmCloud/
│   │   │   ├── llmGroq.py                 # GroqLLM assíncrono (AsyncGroq / Qwen 3)
│   │   │   └── llmGemini.py               # GeminiLLM com Google Search e fallback seguro
│   │   └── LlmLocal/
│   │       ├── llmLocal.py                # OllamaLLM offline (compatível com ollama <=0.3 e >=0.4)
│   │       └── llmChoosingRAM.py          # Seleção automática llama3.1 / gemma2:2b via RAM
│   ├── TextToSpeech/
│   │   ├── base.py                        # Contrato TTSProvider e TTSResult em RAM
│   │   ├── TTSCloud/ttsCloud.py           # EdgeTTSProvider (pt-BR-AntonioNeural + PyAV)
│   │   └── TTSLocal/tts.py                # KokoroTTSProvider offline com concatenação multi-frase
│   └── PipeEnd2End/
│       ├── engine.py                      # Motor unificado VoiceOrchestrator + CLI completa
│       ├── Orchestrador.py                # Atalho no modo direto (--web off)
│       └── OrchestradorInternet.py        # Atalho no modo busca inteligente (--web auto)
└── tests/
    └── test_pipeline.py                   # 15 testes unitários e de integração em memória
```

---

## 🚀 Instalação e Configuração

### 1. Pré-requisitos

- **Python 3.10+** (ambiente testado em **Python 3.11**)
- **PortAudio** (necessário para o `PyAudio`):
  - **macOS:** `brew install portaudio`
  - **Ubuntu/Debian:** `sudo apt install portaudio19-dev`

### 2. Clonar e preparar o ambiente virtual

```bash
git clone https://github.com/arthuneas/EmbbebedInterface.git
cd EmbbebedInterface

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configurar as chaves de API

Copie o modelo `.env.example` para `.env` na raiz do projeto e preencha suas chaves (o arquivo `.env` está protegido no `.gitignore`):

```bash
cp .env.example .env
```

| Variável | Obrigatória? | Uso |
| :--- | :---: | :--- |
| `GROQ_API_KEY` | Sim (padrão) | Inferência rápida em nuvem no `GroqLLM` |
| `GEMINI_API_KEY` | Opcional | Provedor alternativo / plano B automático no `FallbackLLM` |
| `HF_TOKEN` | Opcional | Evita avisos e acelera download do modelo `Faster-Whisper` |

> **Provedores opcionais:** caso deseje usar os modos 100% offline (`Ollama` / `Kokoro TTS`) ou `Google Gemini`, instale os pacotes comentados no final do `requirements.txt`.

---

## 🎙️ Como Executar

```bash
# Modo direto (sem busca na internet — resposta mais rápida)
.venv/bin/python pipeline/PipeEnd2End/Orchestrador.py

# Modo com busca inteligente na internet (só busca quando a pergunta exige)
.venv/bin/python pipeline/PipeEnd2End/OrchestradorInternet.py

# Conversa contínua gravando todas as latências em logs/metrics.csv
.venv/bin/python pipeline/PipeEnd2End/OrchestradorInternet.py --loop --metrics

# Forçar busca web em 100% das perguntas e salvar audio.wav / Resposta.wav
.venv/bin/python pipeline/PipeEnd2End/OrchestradorInternet.py --web on --save-audio

# Usar provedores alternativos (se instalados no .venv)
.venv/bin/python pipeline/PipeEnd2End/Orchestrador.py --llm ollama --tts kokoro
```

### Principais Opções de Linha de Comando (`engine.py`)

| Flag | Valores / Padrão | Descrição |
| :--- | :--- | :--- |
| `--web` | `off` \| `auto` \| `on` | Controla a busca na internet via DuckDuckGo (`DDGS`) |
| `--llm` | `groq` \| `gemini` \| `ollama` | Provedor principal de LLM (padrão: `groq`) |
| `--no-fallback` | flag | Desativa o fallback automático entre LLMs |
| `--tts` | `edge` \| `kokoro` | Motor de síntese vocal (padrão: `edge`) |
| `--seconds` | float (padrão: `4.0`) | Duração da janela de gravação do microfone |
| `--loop` | flag | Mantém conversa contínua sem recarregar o Whisper |
| `--metrics` | flag | Salva métricas de cada turno em `logs/metrics.csv` |
| `--save-audio` | flag | Grava `audio.wav` e `Resposta.wav` para depuração |
| `--no-play` | flag | Não reproduz o áudio gerado (útil em benchmarks) |
| `--verbose` | flag | Ativa logs detalhados (`DEBUG`) no terminal |

---

## ✅ Testes Automatizados

A suíte em `tests/test_pipeline.py` executa **15 testes** em menos de `0,05 s`, totalmente em memória e sem depender de internet ou chaves de API:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -v
```

Os testes cobrem:
- Limpeza de emojis, links e Markdown em `sanitize_for_tts()`;
- Transcodificação MP3 → WAV PCM 16-bit mono 24 kHz em RAM via PyAV;
- Roteamento condicional de busca web (`needs_web_search`) e degradação offline do `WebSearcher`;
- `GroqLLM` assíncrono, fallback do `GeminiLLM`, `OllamaLLM` (dict e objeto) e `FallbackLLM`;
- Concatenação multi-frase no `KokoroTTSProvider` e proteção contra áudio vazio no `EdgeTTSProvider`;
- Guarda de silêncio e exportação de `logs/metrics.csv` no `VoiceOrchestrator`.

---

## 📊 Desempenho e Roadmap

### Referência de Latência (Bancada — Apple Silicon CPU)

| Estágio | Medição / Alvo | Observação |
| :--- | :---: | :--- |
| **STT** (`Faster-Whisper base`, `int8`, `pt`) | `0,55 s` | Medido com `vad_filter=True` (`1,36 s` em silêncio) |
| **Busca Web** (`DDGS`, opcional no modo `auto`) | `<= 2,0 s` | Pulada automaticamente em perguntas gerais |
| **LLM** (`Groq / qwen3.8-27b`) | `0,54 s` | Medido em benchmark com `reasoning_effort="none"` |
| **TTS** (`Edge-TTS + PyAV` em RAM) | `~1,0–1,3 s` | Respostas curtas (`max_tokens=90`, até 2 frases) |
| **Meta Global (PIBITI)** | **`<= 4,0 s`** | Ciclo completo de IA por interação |

### Andamento do Cronograma (12 Meses)

- [x] **Mês 1:** Configuração do ambiente, estudo de I2S, ReSpeaker Lite e protocolo WebSocket.
- [x] **Mês 2:** Prototipagem individual de STT, LLMs (local e nuvem), TTS (local e nuvem) e primeiro orquestrador E2E.
- [x] **Mês 3:** Voz ao vivo, eliminação de alucinações STT, busca web (RAG leve), otimização de latência, refatoração modular e 15 testes automatizados.
- [ ] **Mês 4:** Integração física com a **ESP32** (Arquitetura Híbrida com botão + display OLED SSD1306 e saída pelo DAC interno `GPIO 25`).
- [ ] **Mês 5–6:** Comunicação sem fio bidirecional via **WebSocket** (`ESP32 <-> VoiceOrchestrator.process_audio_bytes()`) e testes integrados.
- [ ] **Mês 7–12:** Moderação pedagógica avançada, testes beta, oficinas em escolas parceiras e análise final dos dados.

---

## 🎓 Créditos e Licença

- **Autor:** Arthur Santos Almeida — Engenharia / Universidade de Brasília (UnB)
- **Orientação:** Prof.ª Dr.ª Carla Maria Chagas e Cavalcante Koike
- **Programa:** PIBITI / UnB
- **Licença:** distribuído sob a [Licença MIT](LICENSE).
