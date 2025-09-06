# visualizar_resultado.py
# Este script usa o modelo treinado para detectar objetos em uma imagem.

import os
import subprocess
import cv2
import matplotlib.pyplot as plt

# --- 1. CONFIGURAÇÃO ---
PROJECT_ROOT = os.getcwd()
DARKNET_DIR = os.path.join(PROJECT_ROOT, "darknet")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "3_output")

# Caminhos para os arquivos, relativos à pasta 'darknet'
weights_path = os.path.abspath(os.path.join(OUTPUT_DIR, "backup", "yolov4-tiny-custom_final.weights"))
cfg_file = "cfg/yolov4-tiny-custom.cfg"
data_file = "data/obj.data"
test_image_path = "imagem_teste.jpg" # O script espera que esta imagem esteja dentro de 'darknet'
executable_path = "./darknet" # O './' indica que será executado do diretório atual
output_image_path = os.path.join(DARKNET_DIR, "predictions.jpg")

# --- 2. PREPARAR IMAGEM DE TESTE ---
if not os.path.exists(os.path.join(DARKNET_DIR, test_image_path)):
    print(f"AVISO: Imagem de teste '{os.path.join(DARKNET_DIR, test_image_path)}' não encontrada.")
    print("Por favor, adicione uma imagem com este nome na pasta 'darknet' para testar.")
    exit()

# --- 3. EXECUÇÃO DA DETECÇÃO ---
# Monta o comando. Note que os caminhos agora são relativos.
command = f"{executable_path} detector test {data_file} {cfg_file} {weights_path} {test_image_path} -thresh 0.3 -dont_show"

print("---> Executando detecção...")
try:
    # CORREÇÃO: Executa o comando de dentro da pasta 'darknet'
    subprocess.run(command, shell=True, check=True, cwd=DARKNET_DIR)
    print("---> Detecção concluída. Imagem 'predictions.jpg' gerada dentro da pasta 'darknet'.")
except subprocess.CalledProcessError as e:
    print("!!!!!!!!!! ERRO AO EXECUTAR A DETECÇÃO !!!!!!!!!!")
    exit()

# --- 4. VISUALIZAÇÃO DO RESULTADO ---
print("---> Exibindo resultado...")
if not os.path.exists(output_image_path):
    print(f"ERRO: A imagem de resultado '{output_image_path}' não foi encontrada.")
else:
    image = cv2.imread(output_image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 12))
    plt.imshow(image_rgb)
    plt.title("Resultado da Detecção")
    plt.axis('off')
    plt.show()
