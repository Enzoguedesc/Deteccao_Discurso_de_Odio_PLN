# Detecção de Discurso de Ódio com PLN

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)

> Projeto acadêmico — Processamento de Linguagem Natural (PLN) | AP2 | Ibmec

## 📌 Sobre o projeto

Este projeto investiga a detecção automática de discurso de ódio em comentários de redes sociais por meio de técnicas de Processamento de Linguagem Natural (PLN), Machine Learning e Deep Learning. O principal desafio é distinguir ataques à identidade de grupos de ofensas comuns, considerando ambiguidades semânticas, ironia, sarcasmo e ruídos característicos da comunicação digital.

A abordagem compara um baseline de **TF-IDF + Regressão Logística** com o fine-tuning de dois modelos Transformers pré-treinados: **BERTimbau Large** e **XLM-RoBERTa Base**. Além das métricas de classificação, são investigados erros, vieses e robustez à ofuscação textual.

## 🎯 Objetivos

- Construir um pipeline de classificação binária de textos.
- Adaptar modelos de linguagem pré-treinados à tarefa de detecção de discurso de ódio.
- Comparar Machine Learning clássico e Deep Learning sob um protocolo experimental comum.
- Investigar o impacto da normalização textual, do desbalanceamento de classes e da ambiguidade semântica.
- Avaliar desempenho, estabilidade entre sementes, erros e limitações dos modelos.

## 📊 Dataset — OLID-BR

Foi utilizado o [OLID-BR](https://huggingface.co/datasets/dougtrajano/olid-br), dataset de identificação de linguagem ofensiva em português brasileiro, disponibilizado no Hugging Face.

A base original contém **6.952 textos** (5.214 de treino e 1.738 de teste). Após a limpeza e a remoção de duplicatas, inclusive entre treino e teste, foram mantidos 6.947 textos.

Como o dataset não fornece um rótulo binário específico de discurso de ódio, o grupo construiu a variável `odio` a partir das categorias racismo, sexismo, LGBTfobia, xenofobia, saúde, aspectos físicos e estilo de vida. Insultos e palavrões, por si só, não definem a classe positiva. Ideologia foi excluída pela definição operacional adotada, e intolerância religiosa não possuía exemplos na base.

Essa definição é uma aproximação experimental, não uma classificação jurídica ou universal de discurso de ódio. As categorias originais são usadas apenas para construção do alvo, EDA e análise de erros; os classificadores recebem somente o texto.

| Conjunto | Textos | Classe ódio |
|---|---:|---:|
| Treinamento | 4.428 | 20,3% |
| Validação | 782 | 20,3% |
| Teste | 1.737 | 19,9% |
| **Total** | **6.947** | — |

## ⚙️ Metodologia

```mermaid
flowchart TD
    A[Dataset OLID-BR] --> B[Construção do alvo binário]
    B --> C[Normalização e deduplicação]
    C --> D[EDA e divisão treino / validação / teste]
    D --> E[TF-IDF + Regressão Logística]
    D --> F[Fine-tuning BERTimbau Large]
    D --> G[Fine-tuning XLM-RoBERTa Base]
    E --> H[Validação e seleção de limiar]
    F --> H
    G --> H
    H --> I[Avaliação no teste]
    I --> J[Análise de erros, vieses e robustez]
```

### 1. Pré-processamento textual

- Remoção de marcadores isolados de anonimização, URLs representadas por marcadores e espaços excedentes.
- Conversão de emojis em descrições textuais em português.
- Redução de repetições excessivas de letras e símbolos.
- Normalização de palavras ofuscadas por substituição de letras por números (*leetspeak*).
- Remoção de textos vazios e duplicatas; preservação da divisão original de teste.
- Preservação de acentos, maiúsculas e pontuação para os Transformers, por carregarem informação semântica.

A mesma função `normalizar()` é aplicada a novas frases durante a inferência.

### 2. Análise exploratória (EDA)

Foram analisadas a distribuição das classes, a relação entre ofensa e ódio, as categorias minoritárias, o comprimento dos comentários, palavras e n-gramas frequentes, ambiguidades e inconsistências de anotação.

### 3. Modelos

| Modelo | Abordagem | Implementação |
|---|---|---|
| TF-IDF + Regressão Logística | Machine Learning clássico | n-gramas de palavras (1–2) e caracteres (3–5), scikit-learn |
| BERTimbau Large | Deep Learning / Transfer Learning | `neuralmind/bert-large-portuguese-cased` |
| XLM-RoBERTa Base | Deep Learning / Transfer Learning | `xlm-roberta-base` |

Os Transformers passam por fine-tuning de todos os pesos, com uma camada de classificação binária. O treinamento utiliza Weighted Cross-Entropy para lidar com o desbalanceamento, padding dinâmico, early stopping e seleção do melhor checkpoint pela validação.

### 4. Configuração experimental

| Parâmetro | Configuração inicial |
|---|---|
| Learning rate | 1e-5 |
| Batch size | 16 |
| Máximo de épocas | 5 |
| Paciência do early stopping | 2 épocas |
| Weight decay | 0,01 |
| Warmup ratio | 0,1 |
| Precisão mista | FP16 |
| Sementes | 42, 123 e 2026 |
| Validação | 15% do treino limpo, estratificada |

O comprimento máximo da tokenização é definido a partir do percentil 99 dos comprimentos no treinamento. O notebook prevê taxas de aprendizado alternativas para XLM-R caso necessário. O limiar de decisão é escolhido para maximizar o F1 da classe ódio na validação. O modelo final é selecionado priorizando recall na validação, com F1 como desempate.

## 📈 Resultados

### Comparação no conjunto de teste

| Modelo | F1 — Ódio | F1-Macro | Precisão — Ódio | Recall — Ódio | Acurácia |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Regressão Logística | 0,524 | 0,684 | 0,439 | 0,652 | 0,765 |
| **BERTimbau** | **0,558 ± 0,006** | **0,712 ± 0,005** | 0,485 ± 0,011 | **0,658 ± 0,006** | 0,793 ± 0,006 |
| XLM-RoBERTa | 0,526 ± 0,020 | 0,699 ± 0,015 | 0,496 ± 0,032 | 0,560 ± 0,006 | 0,799 ± 0,014 |

*Para os Transformers, os resultados representam média ± desvio padrão de três sementes. O baseline corresponde a uma execução.*

O BERTimbau apresentou os maiores valores médios de F1 para a classe ódio e F1-Macro. O ganho sobre o baseline foi modesto e o número de sementes não permite concluir superioridade estatística entre os Transformers. A acurácia deve ser interpretada com cautela devido ao desbalanceamento: prever sempre a classe negativa já produziria aproximadamente 80% de acertos.

### Modelo final

O modelo selecionado foi o **BERTimbau Large**, com semente 123 e limiar de decisão 0,28.

| Métrica no teste | Resultado |
|---|---:|
| F1 — Ódio | 0,559 |
| Precisão — Ódio | 0,483 |
| Recall — Ódio | 0,664 |
| Acurácia | 0,792 |

### Robustez à ofuscação textual

Em um subconjunto de 180 textos positivos corretamente detectados que continham termos explícitos, foram introduzidas substituições de letras por números. A normalização aumentou a proporção de detecções preservadas:

| Condição | Detecções preservadas |
|---|---:|
| Texto original | 100% |
| Texto ofuscado sem normalização | 62% |
| Texto ofuscado com normalização | **94%** |

O ganho foi de **32 pontos percentuais** nesse subconjunto. Essa medida não representa a acurácia ou o recall global do modelo.

## 🔎 Análise de erros e limitações

- Dependência de vocabulário explícito e dificuldade na interpretação de ironia, sarcasmo e ódio implícito.
- Falsos positivos em frases neutras ou positivas que mencionam identidades de grupos, indicando possíveis vieses aprendidos da base.
- Categorias raras, especialmente racismo e xenofobia, com menor cobertura de treinamento.
- Ruído nos rótulos e ausência de uma anotação originalmente dedicada ao discurso de ódio.
- Comentários curtos, ausência do contexto da conversa e palavras corrompidas pela anonimização original.
- Comparação entre arquiteturas de tamanhos diferentes (Large e Base), impedindo atribuir as diferenças exclusivamente ao idioma do pré-treinamento.

O projeto é experimental e acadêmico. O classificador não deve ser utilizado como mecanismo autônomo de moderação sem avaliação adicional e supervisão humana.

## 🛠️ Tecnologias utilizadas

| Categoria | Tecnologias |
|---|---|
| Linguagem | Python |
| Deep Learning | PyTorch, Hugging Face Transformers, Accelerate |
| PLN | Hugging Face Datasets, NLTK, emoji, Regex, TF-IDF |
| Machine Learning | scikit-learn |
| Manipulação de dados | Pandas, NumPy |
| Visualização | Matplotlib, Seaborn |
| Ambiente | Google Colab, Jupyter Notebook, CUDA |

## 🚀 Como executar

1. Abra o notebook [`AP2_Discurso_de_Odio_PLN.ipynb`](AP2_Discurso_de_Odio_PLN%281%29.ipynb) no Google Colab.
2. Em **Ambiente de execução → Alterar o tipo de ambiente de execução**, selecione uma GPU. A execução registrada utilizou uma NVIDIA L4.
3. Execute as células em ordem, começando pela seção de setup, que instala as dependências adicionais:

   ```python
   !pip install -q transformers datasets accelerate emoji
   ```

4. O dataset e os modelos são carregados automaticamente do Hugging Face. É necessário acesso à internet para esses downloads.
5. Execute as etapas de preparação, treinamento, avaliação e análise de erros. Para testar novas frases, utilize a função `classificar()` da seção 12 após concluir o treinamento.

O notebook utiliza CUDA e grava checkpoints em `/content/checkpoints`. O tempo de execução depende da GPU disponível. Os resultados podem variar conforme as versões das bibliotecas e a infraestrutura; as dependências não estão fixadas por versão no notebook original.

## 📂 Estrutura do projeto

```text
.
├── AP2_Discurso_de_Odio_PLN.ipynb   # Pipeline, experimentos e resultados
└── README.md                         # Documentação do projeto
```

## 🔮 Trabalhos futuros

- Revisar e ampliar as anotações específicas de discurso de ódio.
- Balancear categorias minoritárias e incluir exemplos neutros de menções a grupos.
- Avaliar modelos em bases externas e comparar arquiteturas de tamanho equivalente.
- Investigar estratégias de representação do contexto, calibração e mitigação de vieses.

## 👥 Autores

Projeto desenvolvido por Tiago, Viktor, Enzo, Gabriel Couto e Luca, na disciplina de Processamento de Linguagem Natural do Ibmec.

## 📚 Referências

- Trajano, D.; Bordini, R. H.; Vieira, R. (2023). *OLID-BR: offensive language identification dataset for Brazilian Portuguese*. [DOI: 10.1007/s10579-023-09657-0](https://doi.org/10.1007/s10579-023-09657-0).
- Souza, F.; Nogueira, R.; Lotufo, R. (2020). *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*. BRACIS.
- Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Conneau, A. et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale*. ACL.
- Fortuna, P.; Nunes, S. (2018). *A Survey on Automatic Detection of Hate Speech in Text*. ACM Computing Surveys.

A bibliografia completa está na seção 14 do notebook.

## Nota de transparência

Conforme documentado no notebook, ferramentas de IA generativa (Claude e Gemini) foram utilizadas como apoio técnico, metodológico e bibliográfico. As sugestões foram avaliadas pelo grupo e confrontadas com os experimentos. A seção 15 registra esse uso e a reconstrução de parte dos prompts utilizados durante o desenvolvimento.

> Aviso: o dataset e as saídas do notebook podem conter linguagem ofensiva ou discriminatória, exclusivamente no contexto de pesquisa e avaliação de modelos.
