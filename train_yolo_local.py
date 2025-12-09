import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from ultralytics import YOLO
import torch
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

# ⚠️ AJUSTE ESTES CAMINHOS PARA O SEU SISTEMA ⚠️
BASE_DIR = Path(__file__).resolve().parent
DATASET_SOURCE = BASE_DIR / "dataset_completo" / "dataset"  # Onde estão as imagens
WORK_DIR = BASE_DIR / "yolo_workspace"                      # Diretório de trabalho
OUTPUT_DIR = BASE_DIR / "yolo_results"                      # Resultados finais

# Configurações de treinamento
TRAIN_EPOCHS = 20           # Total de épocas
BATCH_SIZE = 16             # Ajuste conforme memória da GPU (16, 24, 32)
IMAGE_SIZE = 416            # Tamanho da imagem
MODEL_SIZE = 'n'            # 'n' (nano), 's' (small), 'm' (medium)
SAVE_CHECKPOINT_EVERY = 10  # Salvar checkpoint a cada N épocas

# ============================================================================
# FUNÇÃO 1: VERIFICAÇÃO DO AMBIENTE
# ============================================================================

def check_environment():
    """Verifica CUDA, GPU e configurações."""
    
    print("\n" + "="*80)
    print(" "*25 + "VERIFICAÇÃO DO AMBIENTE")
    print("="*80)
    
    # PyTorch e CUDA
    print(f"\n🔧 PyTorch versão: {torch.__version__}")
    print(f"🔧 CUDA disponível: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✅ GPU detectada: {gpu_name}")
        print(f"   CUDA versão: {torch.version.cuda}")
        
        # Informações da GPU
        gpu_props = torch.cuda.get_device_properties(0)
        total_memory = gpu_props.total_memory / (1024**3)  # GB
        print(f"   Memória total: {total_memory:.2f} GB")
        
        # Memória disponível
        try:
            free_memory = torch.cuda.mem_get_info()[0] / (1024**3)
            print(f"   Memória livre: {free_memory:.2f} GB")
        except:
            pass  # Algumas GPUs não suportam mem_get_info
        
        # Recomendação de batch size baseada na memória
        if total_memory < 4:
            recommended_batch = 8
            print(f"\n💡 Recomendação: BATCH_SIZE = 8-16 (GPU com pouca VRAM)")
        elif total_memory < 6:
            recommended_batch = 16
            print(f"\n💡 Recomendação: BATCH_SIZE = 16-24 (GPU média)")
        elif total_memory < 8:
            recommended_batch = 24
            print(f"\n💡 Recomendação: BATCH_SIZE = 24-32 (GPU boa)")
        else:
            recommended_batch = 32
            print(f"\n💡 Recomendação: BATCH_SIZE = 32-64 (GPU potente)")
        
        if BATCH_SIZE > recommended_batch + 8:
            print(f"   ⚠️  AVISO: BATCH_SIZE configurado ({BATCH_SIZE}) pode ser alto demais!")
            print(f"   Se der erro de memória, reduza para {recommended_batch}")
    else:
        print("❌ GPU não disponível! O treinamento será MUITO LENTO na CPU.")
        print("   Verifique:")
        print("   1. Drivers NVIDIA instalados")
        print("   2. PyTorch instalado com suporte CUDA")
        print("   3. Execute: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        response = input("\n   Continuar mesmo assim? (s/n): ")
        if response.lower() != 's':
            exit(0)
    
    print("="*80)


# ============================================================================
# FUNÇÃO 2: PREPARAÇÃO DO DATASET
# ============================================================================

def prepare_yolo_dataset(source_dir, output_dir, train_ratio=0.7, val_ratio=0.15):
    """
    Prepara dataset no formato YOLO.
    Suporta apenas imagens .png
    """
    
    print("\n" + "="*80)
    print(" "*25 + "PREPARANDO DATASET PARA YOLO")
    print("="*80)
    
    source_path = Path(source_dir)
    
    # Validar diretório
    if not source_path.exists():
        raise FileNotFoundError(f"❌ Diretório não encontrado: {source_dir}")
    
    # Criar estrutura
    for split in ['train', 'val', 'test']:
        Path(f'{output_dir}/images/{split}').mkdir(parents=True, exist_ok=True)
        Path(f'{output_dir}/labels/{split}').mkdir(parents=True, exist_ok=True)
    
    # Listar imagens PNG
    image_files = list(source_path.glob('*.png'))
    print(f"\n📊 Total de imagens .png encontradas: {len(image_files)}")
    
    if len(image_files) == 0:
        raise FileNotFoundError(f"❌ Nenhuma imagem .png encontrada em: {source_dir}")
    
    # Verificar labels
    labels_found = 0
    for img in image_files[:10]:
        if img.with_suffix('.txt').exists():
            labels_found += 1
    
    print(f"📊 Labels verificados (amostra): {labels_found}/10")
    
    if labels_found == 0:
        raise FileNotFoundError(f"❌ Nenhum label .txt encontrado!")
    
    # Agrupar por placa
    plate_groups = {}
    for img_path in image_files:
        plate_id = img_path.stem.split('_')[0][:5]
        if plate_id not in plate_groups:
            plate_groups[plate_id] = []
        plate_groups[plate_id].append(img_path)
    
    unique_plates = list(plate_groups.keys())
    print(f"📊 Placas únicas identificadas: {len(unique_plates)}")
    
    # Split estratificado
    train_plates, temp_plates = train_test_split(
        unique_plates, train_size=train_ratio, random_state=42
    )
    val_size = val_ratio / (val_ratio + (1 - train_ratio - val_ratio))
    val_plates, test_plates = train_test_split(
        temp_plates, train_size=val_size, random_state=42
    )
    
    splits = {
        'train': train_plates,
        'val': val_plates,
        'test': test_plates
    }
    
    stats = {'train': 0, 'val': 0, 'test': 0}
    
    print("\n📂 Distribuindo arquivos...")
    for split_name, plates in splits.items():
        print(f"   Processando {split_name}...", end=' ')
        for plate_id in plates:
            for img_path in plate_groups[plate_id]:
                # Copiar imagem
                dst_img = f'{output_dir}/images/{split_name}/{img_path.name}'
                shutil.copy2(img_path, dst_img)
                
                # Copiar label
                label_path = img_path.with_suffix('.txt')
                if label_path.exists():
                    dst_label = f'{output_dir}/labels/{split_name}/{label_path.name}'
                    shutil.copy2(label_path, dst_label)
                    stats[split_name] += 1
        print(f"✓ {stats[split_name]} imagens")
    
    # Criar data.yaml
    class_names = {}
    for i in range(10):
        class_names[i] = str(i)
    letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    for i, letter in enumerate(letters):
        class_names[10 + i] = letter
    
    data_yaml_content = {
        'path': str(Path(output_dir).absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': 36,
        'names': class_names
    }
    
    yaml_path = f'{output_dir}/data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml_content, f, sort_keys=False)
    
    print("\n" + "="*80)
    print("✅ DATASET PREPARADO COM SUCESSO!")
    print("="*80)
    print(f"Train: {len(train_plates)} placas ({stats['train']} imagens)")
    print(f"Val:   {len(val_plates)} placas ({stats['val']} imagens)")
    print(f"Test:  {len(test_plates)} placas ({stats['test']} imagens)")
    print(f"\n📄 Arquivo de configuração: {yaml_path}")
    print("="*80)
    
    return yaml_path


# ============================================================================
# FUNÇÃO 3: TREINAMENTO COM CHECKPOINTS
# ============================================================================

def train_yolo_model(data_yaml, epochs, batch, imgsz, model_size):
    """Treina modelo YOLOv11 com suporte a retomada."""
    
    print("\n" + "="*80)
    print(" "*25 + "INICIANDO TREINAMENTO YOLOv11")
    print("="*80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    project_dir = f'{WORK_DIR}/runs/detect'
    experiment_name = 'plate_chars_yolo11'
    weights_dir = f'{project_dir}/{experiment_name}/weights'
    
    # Verificar checkpoint existente
    last_checkpoint = Path(f'{weights_dir}/last.pt')
    
    if last_checkpoint.exists():
        print("\n✅ CHECKPOINT ENCONTRADO! Retomando treinamento...")
        print(f"   Arquivo: {last_checkpoint}")
        
        model = YOLO(str(last_checkpoint))
        
        # Verificar época atual
        results_csv = Path(f'{project_dir}/{experiment_name}/results.csv')
        if results_csv.exists():
            df = pd.read_csv(results_csv)
            current_epoch = len(df)
            print(f"   Época atual: {current_epoch}/{epochs}")
            
            if current_epoch >= epochs:
                print(f"\n✅ TREINAMENTO JÁ CONCLUÍDO!")
                return model, str(Path(f'{weights_dir}/best.pt'))
        
        print("\n🚀 Retomando treinamento...")
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            resume=True,
            project=project_dir,
            name=experiment_name,
            exist_ok=True
        )
    else:
        print("\n🆕 INICIANDO NOVO TREINAMENTO...")
        print(f"   Modelo: yolo11{model_size}.pt")
        print(f"   Épocas: {epochs}")
        print(f"   Batch size: {batch}")
        print(f"   Image size: {imgsz}")
        print(f"   Device: {device}")
        
        model_name = f'yolo11{model_size}.pt'
        model = YOLO(model_name)
        
        print(f"\n🚀 Iniciando treinamento...\n")
        
        # Limpar memória GPU antes de começar
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            
            # Otimizações
            patience=20,
            save=True,
            save_period=SAVE_CHECKPOINT_EVERY,
            plots=True,
            val=True,
            amp=True,  # Mixed precision training (mais rápido)
            
            # Diretórios
            project=project_dir,
            name=experiment_name,
            exist_ok=True,
            
            # Hiperparâmetros
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            
            # Data augmentation
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=10.0,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.0,
            
            # Performance
            workers=4,  # Ajuste conforme seu CPU
            cache=False,  # True usa mais RAM mas é mais rápido
        )
    
    best_model_path = f'{weights_dir}/best.pt'
    
    print("\n" + "="*80)
    print("✅ TREINAMENTO CONCLUÍDO!")
    print("="*80)
    print(f"📁 Melhor modelo: {best_model_path}")
    print(f"📁 Último checkpoint: {weights_dir}/last.pt")
    print(f"📁 Resultados: {project_dir}/{experiment_name}/")
    print("="*80)
    
    return results, best_model_path


# ============================================================================
# FUNÇÃO 4: AVALIAÇÃO DO MODELO
# ============================================================================

def calculate_iou(box1, box2):
    """Calcula IoU entre duas bounding boxes."""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)
    
    inter_area = max(0, inter_xmax - inter_xmin) * max(0, inter_ymax - inter_ymin)
    
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def parse_yolo_label(label_path, img_width, img_height):
    """Converte anotações YOLO para coordenadas absolutas."""
    boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
                
            cls = int(parts[0])
            x_center = float(parts[1]) * img_width
            y_center = float(parts[2]) * img_height
            width = float(parts[3]) * img_width
            height = float(parts[4]) * img_height
            
            x_min = x_center - width / 2
            y_min = y_center - height / 2
            x_max = x_center + width / 2
            y_max = y_center + height / 2
            
            boxes.append({
                'class': cls,
                'bbox': [x_min, y_min, x_max, y_max]
            })
    return boxes


def evaluate_model(model_path, test_images_dir, test_labels_dir, 
                   iou_threshold=0.5, conf_threshold=0.25):
    """Avalia modelo no conjunto de teste."""
    
    print("\n" + "="*80)
    print(" "*25 + "AVALIANDO MODELO NO TESTE")
    print("="*80)
    
    model = YOLO(model_path)
    
    all_ious = []
    y_true = []
    y_pred = []
    
    test_images = sorted(Path(test_images_dir).glob('*.png'))
    
    print(f"\n📊 Imagens de teste: {len(test_images)}")
    print(f"⏳ Processando...\n")
    
    for idx, img_path in enumerate(test_images, 1):
        if idx % 100 == 0:
            print(f"   Progresso: {idx}/{len(test_images)} ({idx/len(test_images)*100:.1f}%)")
        
        label_path = Path(test_labels_dir) / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue
        
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        
        gt_boxes = parse_yolo_label(label_path, w, h)
        
        # Predição
        results = model(img, verbose=False, conf=conf_threshold)[0]
        pred_boxes = []
        
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            
            pred_boxes.append({
                'class': cls,
                'bbox': [x1, y1, x2, y2],
                'conf': conf
            })
        
        # Matching
        matched_gt = set()
        matched_pred = set()
        
        for i, pred in enumerate(pred_boxes):
            best_iou = 0
            best_gt_idx = -1
            
            for j, gt in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                
                iou = calculate_iou(pred['bbox'], gt['bbox'])
                
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j
            
            if best_iou >= iou_threshold and best_gt_idx != -1:
                matched_gt.add(best_gt_idx)
                matched_pred.add(i)
                all_ious.append(best_iou)
                
                y_true.append(gt_boxes[best_gt_idx]['class'])
                y_pred.append(pred['class'])
        
        for j, gt in enumerate(gt_boxes):
            if j not in matched_gt:
                y_true.append(gt['class'])
                y_pred.append(-1)
        
        for i, pred in enumerate(pred_boxes):
            if i not in matched_pred:
                y_true.append(-1)
                y_pred.append(pred['class'])
    
    # Calcular métricas
    mean_iou = np.mean(all_ious) if all_ious else 0
    
    valid_mask = [(t != -1 and p != -1) for t, p in zip(y_true, y_pred)]
    y_true_valid = [y_true[i] for i in range(len(y_true)) if valid_mask[i]]
    y_pred_valid = [y_pred[i] for i in range(len(y_pred)) if valid_mask[i]]
    
    if y_true_valid and y_pred_valid:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true_valid, y_pred_valid, average='weighted', zero_division=0
        )
        
        unique_classes = sorted(set(y_true_valid + y_pred_valid))
        cm = confusion_matrix(y_true_valid, y_pred_valid, labels=unique_classes)
    else:
        precision = recall = f1 = 0
        cm = np.array([[0]])
        unique_classes = []
    
    tp = sum(valid_mask)
    fn = sum([t != -1 and p == -1 for t, p in zip(y_true, y_pred)])
    fp = sum([t == -1 and p != -1 for t, p in zip(y_true, y_pred)])
    
    metrics = {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'mean_iou': mean_iou,
        'confusion_matrix': cm,
        'class_labels': unique_classes,
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn,
        'total_detections': len(all_ious),
        'total_gt': len([t for t in y_true if t != -1])
    }
    
    print("\n" + "="*80)
    print("✅ AVALIAÇÃO CONCLUÍDA!")
    print("="*80)
    
    return metrics


# ============================================================================
# FUNÇÃO 5: GERAR RELATÓRIO E VISUALIZAÇÕES
# ============================================================================

def plot_confusion_matrix(cm, class_labels, save_path):
    """Plota matriz de confusão."""
    
    class_names_map = {}
    for i in range(10):
        class_names_map[i] = str(i)
    letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    for i, letter in enumerate(letters):
        class_names_map[10 + i] = letter
    
    class_names = [class_names_map.get(c, str(c)) for c in class_labels]
    
    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Contagem'})
    
    plt.title('Matriz de Confusão - Detecção de Caracteres em Placas', 
              fontsize=18, fontweight='bold', pad=20)
    plt.ylabel('Classe Real', fontsize=14)
    plt.xlabel('Classe Predita', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Matriz de confusão salva: {save_path}")


def generate_report(metrics, output_path):
    """Gera relatório detalhado."""
    
    report = f"""
{'='*80}
RELATÓRIO DE AVALIAÇÃO - YOLOv11
Detecção de Caracteres em Placas Veiculares
Universidade do Vale do Itajaí - Processamento de Imagens
{'='*80}

MÉTRICAS DE DESEMPENHO:
-----------------------
Precisão (Precision):  {metrics['precision']:.4f}  ({metrics['precision']*100:.2f}%)
Revocação (Recall):    {metrics['recall']:.4f}  ({metrics['recall']*100:.2f}%)
F1-Score:              {metrics['f1_score']:.4f}  ({metrics['f1_score']*100:.2f}%)
IoU Médio:             {metrics['mean_iou']:.4f}  ({metrics['mean_iou']*100:.2f}%)

ESTATÍSTICAS:
-------------
Verdadeiros Positivos (TP):  {metrics['true_positives']}
Falsos Positivos (FP):       {metrics['false_positives']}
Falsos Negativos (FN):       {metrics['false_negatives']}

Total de ground truth:       {metrics['total_gt']}
Total de detecções corretas: {metrics['total_detections']}

INTERPRETAÇÃO:
--------------
• Precisão: {metrics['precision']*100:.1f}% das detecções estão corretas
• Recall: {metrics['recall']*100:.1f}% dos caracteres foram detectados
• F1-Score: Balanceamento entre precisão e recall
• IoU: Qualidade média do posicionamento das bounding boxes

{'='*80}
Data: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}
Hardware: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}
{'='*80}
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(report)
    print(f"✓ Relatório salvo: {output_path}")


# ============================================================================
# FUNÇÃO PRINCIPAL
# ============================================================================

def main():
    """Pipeline completo de treinamento."""
    
    print("\n" + "="*80)
    print(" "*15 + "YOLOv11 - DETECÇÃO DE CARACTERES EM PLACAS")
    print(" "*25 + "Treinamento Local")
    print("="*80)
    
    # 1. Verificar ambiente
    check_environment()
    
    # 2. Criar diretórios
    Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    # 3. Preparar dataset
    print("\n[ETAPA 1/4] Preparando dataset...")
    dataset_yolo = f'{WORK_DIR}/dataset_yolo'
    
    if not Path(f'{dataset_yolo}/data.yaml').exists():
        data_yaml = prepare_yolo_dataset(
            source_dir=DATASET_SOURCE,
            output_dir=dataset_yolo,
            train_ratio=0.7,
            val_ratio=0.15
        )
    else:
        data_yaml = f'{dataset_yolo}/data.yaml'
        print(f"✅ Dataset já preparado: {data_yaml}")
    
    # 4. Treinar modelo
    print("\n[ETAPA 2/4] Treinando modelo...")
    print(f"⏰ Aguarde... O treinamento pode levar várias horas")
    
    input("\nPressione ENTER para iniciar o treinamento (ou Ctrl+C para cancelar)...")
    
    results, model_path = train_yolo_model(
        data_yaml=data_yaml,
        epochs=TRAIN_EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        model_size=MODEL_SIZE
    )
    
    # 5. Avaliar modelo
    print("\n[ETAPA 3/4] Avaliando modelo...")
    metrics = evaluate_model(
        model_path=model_path,
        test_images_dir=f'{dataset_yolo}/images/test',
        test_labels_dir=f'{dataset_yolo}/labels/test',
        iou_threshold=0.5,
        conf_threshold=0.25
    )
    
    # 6. Gerar relatórios
    print("\n[ETAPA 4/4] Gerando relatório e visualizações...")
    
    report_path = f'{OUTPUT_DIR}/relatorio_final.txt'
    conf_matrix_path = f'{OUTPUT_DIR}/matriz_confusao.png'
    
    generate_report(metrics, report_path)
    plot_confusion_matrix(metrics['confusion_matrix'], metrics['class_labels'], conf_matrix_path)
    
    # Copiar arquivos importantes
    shutil.copy2(model_path, f'{OUTPUT_DIR}/best_model.pt')
    
    results_img = f'{WORK_DIR}/runs/detect/plate_chars_yolo11/results.png'
    if Path(results_img).exists():
        shutil.copy2(results_img, f'{OUTPUT_DIR}/curvas_treinamento.png')
    
    print("\n" + "="*80)
    print(" "*25 + "🎉 PIPELINE CONCLUÍDO!")
    print("="*80)
    print(f"\n📁 Resultados salvos em: {OUTPUT_DIR}")
    print(f"   • best_model.pt")
    print(f"   • relatorio_final.txt")
    print(f"   • matriz_confusao.png")
    print(f"   • curvas_treinamento.png")
    print("\n" + "="*80)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Treinamento interrompido pelo usuário.")
        print("💾 Checkpoints salvos. Execute novamente para retomar.")
    except Exception as e:
        print(f"\n❌ ERRO: {e}")
        import traceback
        traceback.print_exc()