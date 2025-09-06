# configurar_projeto.py
# Script final e robusto para configurar o projeto YOLO.

import os
import subprocess
import shutil
from roboflow import Roboflow

# ==============================================================================
#      ⬇️ PREENCHA SUAS INFORMAÇÕES OBRIGATÓRIAS AQUI ⬇️
# ==============================================================================
ROBOFLOW_API_KEY = "BRsxR8R487MfPMHTD2fY"
ROBOFLOW_WORKSPACE_ID = "braulio-l6kcp"
ROBOFLOW_PROJECT_ID = "football-players-detection-3zvbc-yhmar"
# O número da versão do dataset que você quer baixar (geralmente 1)
ROBOFLOW_VERSION = 1
# ==============================================================================


# --- Funções Auxiliares ---
def run_command(command, working_dir="."):
    print(f"\n---> Executando: '{command}'")
    try:
        subprocess.run(command, shell=True, check=True, cwd=working_dir, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"\n!!!!!!!!!! ERRO AO EXECUTAR COMANDO !!!!!!!!!!")
        print(f"Comando '{e.cmd}' falhou.")
        print(f"Saída de Erro:\n{e.stderr}")
        exit(1)

def edit_makefile(darknet_dir):
    print("---> Modificando o Makefile...")
    makefile_path = os.path.join(darknet_dir, "Makefile")
    with open(makefile_path, 'r') as f:
        content = f.read()
    content = content.replace("GPU=0", "GPU=1")
    content = content.replace("CUDNN=0", "CUDNN=1")
    content = content.replace("OPENCV=0", "OPENCV=1")
    old_arch = "ARCH= -gencode arch=compute_52,code=sm_52 -gencode arch=compute_61,code=sm_61"
    new_arch = "ARCH= -gencode arch=compute_86,code=sm_86"
    content = content.replace(old_arch, new_arch)
    with open(makefile_path, 'w') as f:
        f.write(content)
    print("     Makefile modificado com sucesso.")

# --- FLUXO PRINCIPAL ---
if __name__ == "__main__":
    PROJECT_ROOT = os.getcwd()
    DARKNET_DIR = os.path.join(PROJECT_ROOT, "darknet")
    DATASET_DIR = os.path.join(PROJECT_ROOT, "2_dataset")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "3_output")

    print("="*50)
    print("INICIANDO CONFIGURAÇÃO AUTOMATIZADA DO PROJETO YOLO")
    print("="*50)

    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(DARKNET_DIR):
        run_command(f"git clone https://github.com/AlexeyAB/darknet.git {DARKNET_DIR}")

    edit_makefile(DARKNET_DIR)
    run_command("make clean", working_dir=DARKNET_DIR)
    run_command("make", working_dir=DARKNET_DIR)

    print("\n---> Acessando o Roboflow...")

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE_ID).project(ROBOFLOW_PROJECT_ID)
    version = project.version(ROBOFLOW_VERSION)

    class_names = list(project.classes.keys())
    num_classes = len(class_names)
    print(f"---> Dataset com {num_classes} classes encontrado: {class_names}")

    dataset_path = os.path.join(DATASET_DIR, ROBOFLOW_PROJECT_ID)
    if not os.path.exists(os.path.join(dataset_path, "train")): # Checa se a subpasta train existe
        if os.path.exists(dataset_path):
            shutil.rmtree(dataset_path)
        print("\n---> Baixando seu dataset do Roboflow...")
        dataset = version.download("darknet", location=dataset_path)
    else:
        print(f"---> Dataset já parece existir. Pulando download.")

    print("\n---> Configurando arquivos do projeto YOLO...")

    # --- CORREÇÃO APLICADA AQUI ---
    # Gera os arquivos train.txt e valid.txt manualmente a partir das pastas de imagens
    print("     Gerando train.txt e valid.txt a partir das imagens baixadas...")
    train_txt_path = os.path.join(dataset_path, 'train.txt')
    valid_txt_path = os.path.join(dataset_path, 'valid.txt')

    train_image_dir = os.path.join(dataset_path, 'train')
    valid_image_dir = os.path.join(dataset_path, 'valid')

    with open(train_txt_path, 'w') as f:
        for img in os.listdir(train_image_dir):
            if img.endswith('.jpg'):
                f.write(os.path.abspath(os.path.join(train_image_dir, img)) + '\n')

    with open(valid_txt_path, 'w') as f:
        for img in os.listdir(valid_image_dir):
            if img.endswith('.jpg'):
                f.write(os.path.abspath(os.path.join(valid_image_dir, img)) + '\n')

    names_path = os.path.join(DARKNET_DIR, 'data', 'obj.names')
    with open(names_path, 'w') as f:
        f.write('\n'.join(class_names))

    backup_path = os.path.abspath(os.path.join(OUTPUT_DIR, 'backup'))
    os.makedirs(backup_path, exist_ok=True)

    data_file_path = os.path.join(DARKNET_DIR, 'data', 'obj.data')
    with open(data_file_path, 'w') as f:
        f.write(f"classes = {num_classes}\n")
        f.write(f"train = {os.path.abspath(train_txt_path)}\n")
        f.write(f"valid = {os.path.abspath(valid_txt_path)}\n")
        f.write(f"names = {os.path.abspath(names_path)}\n")
        f.write(f"backup = {backup_path}/\n")

    cfg_path = os.path.join(DARKNET_DIR, 'cfg')
    custom_cfg_path = os.path.join(cfg_path, 'yolov4-tiny-custom.cfg')
    shutil.copy(os.path.join(cfg_path, 'yolov4-tiny.cfg'), custom_cfg_path)
    filters = (num_classes + 5) * 3
    max_batches = max(6000, num_classes * 2000)
    steps1 = int(max_batches * 0.8)
    steps2 = int(max_batches * 0.9)

    with open(custom_cfg_path, 'r') as f:
        cfg_content = f.read()

    cfg_content = cfg_content.replace('max_batches = 500200', f'max_batches = {max_batches}')
    cfg_content = cfg_content.replace('steps=400000,450000', f'steps={steps1},{steps2}')
    cfg_content = cfg_content.replace('classes=80', f'classes={num_classes}', 2)
    cfg_content = cfg_content.replace('filters=255', f'filters={filters}', 2)

    with open(custom_cfg_path, 'w') as f:
        f.write(cfg_content)
    print("     Arquivos de configuração do Darknet criados e ajustados.")

    weights_file = os.path.join(DARKNET_DIR, "yolov4-tiny.conv.29")
    if not os.path.exists(weights_file):
        run_command(f"wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.conv.29 -O {weights_file}")

    print("\n\n" + "="*60)
    print("✅ SUCESSO! PROJETO CONFIGURADO.")
    print("="*60)
    print("\nPara iniciar o treinamento, execute os seguintes comandos no seu terminal:")
    print("(Certifique-se de que seu ambiente .venv está ativo)")
    print(f"\n1. Entre na pasta darknet: cd {DARKNET_DIR}")
    print("\n2. Execute o comando de treino:")
    print("   ./darknet detector train data/obj.data cfg/yolov4-tiny-custom.cfg yolov4-tiny.conv.29 -map\n")
