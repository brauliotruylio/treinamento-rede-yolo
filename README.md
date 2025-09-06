# Projeto de Detecção de Jogadores de Futebol com YOLO

Este projeto utiliza a arquitetura YOLO (You Only Look Once) para treinar um modelo de detecção de objetos focado em identificar jogadores de futebol, goleiros e árbitros.

O ambiente foi configurado e treinado em um PC local com Linux e uma GPU NVIDIA.

## Estrutura do Projeto

- `yolo-treinamento/`: Pasta raiz.
  - `1_notebooks/`: Contém os notebooks Jupyter para experimentação.
  - `2_dataset/`: (Ignorado pelo Git) Pasta para armazenar os dados.
  - `3_output/`: (Ignorado pelo Git) Pasta para salvar os pesos do modelo treinado.
  - `darknet/`: Submódulo com o código-fonte do Darknet.
  - `configurar_projeto.py`: Script de automação que configura o ambiente.
  - `visualizar_resultado.py`: Script para testar o modelo treinado.
  - `.gitignore`: Especifica os arquivos a serem ignorados pelo Git.
  - `requirements.txt`: Lista de dependências Python.

## Como Executar

1. **Clone o repositório e o submódulo Darknet:**
   ```bash
   git clone --recurse-submodules [URL_DO_SEU_REPOSITORIO]
