# 🎹 Gerador de Músicas com LSTM

Projeto de Inteligência Artificial que **gera música automaticamente** usando uma rede neural recorrente (LSTM). O modelo aprende padrões de composições de piano em formato MIDI e prevê, nota por nota, uma nova sequência musical.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SEU_USUARIO/lstm-music-generator/blob/main/notebooks/geracao_musical_lstm.ipynb)

## Como funciona

1. **Dados:** arquivos MIDI do dataset [MAESTRO v2.0.0](https://magenta.tensorflow.org/datasets/maestro) (performances de piano).
2. **Pré-processamento:** cada nota vira três valores: `pitch` (altura), `step` (tempo desde a nota anterior) e `duration` (duração), com `pitch` normalizado por 128.
3. **Sequências:** janelas deslizantes de 25 notas servem de entrada; a nota seguinte é o alvo.
4. **Modelo:** uma camada `LSTM(128)` com três saídas:
   - `pitch`: classificação entre 128 notas (logits);
   - `step` e `duration`: regressão.
5. **Treino:** Adam (lr = 0,005), batch de 64, até 50 épocas com `EarlyStopping` e checkpoints. Pesos das perdas: pitch 0,05 / step 1,0 / duration 1,0.
6. **Geração:** a partir de uma sequência inicial, o modelo prevê a próxima nota repetidamente. A **temperatura** controla o quão previsível ou criativo é o resultado.

## Como executar

1. Clique no botão **Open in Colab** acima.
2. Execute as células em ordem (o dataset é baixado automaticamente).
3. Para rodar localmente: `pip install -r requirements.txt` e instale o FluidSynth no sistema.

## Estrutura

```
├── notebooks/geracao_musical_lstm.ipynb   # projeto completo
├── samples/                               # músicas geradas (adicione seus .mid/.mp3)
├── requirements.txt
└── README.md
```

## Resultados

Na última época do treino (50/50), a perda total foi de aproximadamente 0,19 (pitch ≈ 3,21; step ≈ 0,008; duration ≈ 0,017).

🎧 *Adicione aqui exemplos da pasta `samples/`.*

## Próximos passos

- Treinar com mais arquivos MIDI (hoje são usados apenas 5).
- Empilhar mais camadas LSTM e usar `Dropout`.
- Separar conjunto de validação.
- Exportar a música gerada como `.mid` e `.wav`.

## Créditos

- Estrutura base adaptada do tutorial [Generate music with an RNN](https://www.tensorflow.org/tutorials/audio/music_generation) (TensorFlow, licença Apache 2.0).
- Dataset: [MAESTRO v2.0.0](https://magenta.tensorflow.org/datasets/maestro), do projeto Magenta (Google), licença CC BY-NC-SA 4.0.

## Licença

Defina a licença do seu projeto (por exemplo, MIT) adicionando um arquivo `LICENSE`.
