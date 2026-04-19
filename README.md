## Hand Tracking com Python

Este projeto faz rastreamento de mao em tempo real usando webcam com MediaPipe e OpenCV.
Ele usa a API nova `mediapipe.tasks`.

### Requisitos

- Python 3.12+

### Instalar dependencias

```bash
uv sync
```

### Executar

```bash
uv run python main.py
```

Na primeira execucao, o arquivo de modelo da IA da mao e baixado automaticamente para `models/hand_landmarker.task`.

### Controles

- `Q`: sair da aplicacao
