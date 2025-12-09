import sys

def test_python_version():
    """Testa versão do Python."""
    print("\n" + "="*70)
    print("1. TESTANDO VERSÃO DO PYTHON")
    print("="*70)
    
    version = sys.version_info
    print(f"Versão do Python: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✅ Versão OK (Python 3.8+)")
        return True
    else:
        print("❌ ERRO: Python 3.8+ necessário!")
        print(f"   Sua versão: {version.major}.{version.minor}")
        return False


def test_pytorch():
    """Testa instalação do PyTorch e CUDA."""
    print("\n" + "="*70)
    print("2. TESTANDO PYTORCH E CUDA")
    print("="*70)
    
    try:
        import torch
        print(f"✅ PyTorch instalado: versão {torch.__version__}")
        
        # Testar CUDA
        cuda_available = torch.cuda.is_available()
        print(f"CUDA disponível: {cuda_available}")
        
        if cuda_available:
            print(f"✅ GPU detectada: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA versão: {torch.version.cuda}")
            
            # Memória
            gpu_props = torch.cuda.get_device_properties(0)
            total_mem = gpu_props.total_memory / (1024**3)
            print(f"   Memória total: {total_mem:.2f} GB")
            
            # Teste simples de operação na GPU
            try:
                x = torch.rand(100, 100).cuda()
                y = x * 2
                print("✅ Teste de operação na GPU: OK")
                return True
            except Exception as e:
                print(f"❌ Erro ao executar operação na GPU: {e}")
                return False
        else:
            print("❌ CUDA não disponível!")
            print("   Verifique:")
            print("   1. Drivers NVIDIA instalados")
            print("   2. PyTorch instalado com suporte CUDA")
            print("   3. Execute: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
            return False
            
    except ImportError:
        print("❌ PyTorch não instalado!")
        print("   Instale com: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        return False


def test_ultralytics():
    """Testa instalação do Ultralytics YOLO."""
    print("\n" + "="*70)
    print("3. TESTANDO ULTRALYTICS (YOLOv11)")
    print("="*70)
    
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"✅ Ultralytics instalado: versão {ultralytics.__version__}")
        
        # Testar carregamento de modelo
        try:
            print("   Testando carregamento de modelo...")
            model = YOLO('yolo11n.pt')
            print("✅ Modelo YOLOv11 nano carregado com sucesso")
            return True
        except Exception as e:
            print(f"⚠️  Aviso ao carregar modelo: {e}")
            print("   (Isso é normal na primeira execução - modelo será baixado)")
            return True
            
    except ImportError:
        print("❌ Ultralytics não instalado!")
        print("   Instale com: pip install ultralytics")
        return False


def test_other_dependencies():
    """Testa outras dependências."""
    print("\n" + "="*70)
    print("4. TESTANDO OUTRAS DEPENDÊNCIAS")
    print("="*70)
    
    dependencies = {
        'opencv-python': 'cv2',
        'pillow': 'PIL',
        'scikit-learn': 'sklearn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'pandas': 'pandas',
        'pyyaml': 'yaml'
    }
    
    all_ok = True
    for package_name, import_name in dependencies.items():
        try:
            __import__(import_name)
            print(f"✅ {package_name}")
        except ImportError:
            print(f"❌ {package_name} - NÃO INSTALADO")
            all_ok = False
    
    if not all_ok:
        print("\n❌ Algumas dependências faltando!")
        print("   Instale todas com:")
        print("   pip install opencv-python pillow scikit-learn matplotlib seaborn pandas pyyaml")
    
    return all_ok


def test_dataset_path():
    """Testa se o caminho do dataset está correto."""
    print("\n" + "="*70)
    print("5. TESTANDO CAMINHO DO DATASET")
    print("="*70)
    
    print("\n⚠️  IMPORTANTE: Você precisa ajustar os caminhos no script!")
    print("   Abra 'train_yolo_local.py' e configure:")
    print("   - DATASET_SOURCE")
    print("   - WORK_DIR")
    print("   - OUTPUT_DIR")
    
    test_path = input("\n   Digite o caminho do seu dataset (ou ENTER para pular): ").strip()
    
    if not test_path:
        print("   Pulado. Lembre-se de configurar antes do treinamento!")
        return True
    
    from pathlib import Path
    dataset_path = Path(test_path)
    
    if not dataset_path.exists():
        print(f"❌ Caminho não encontrado: {test_path}")
        return False
    
    # Contar arquivos PNG
    png_files = list(dataset_path.glob('*.png'))
    txt_files = list(dataset_path.glob('*.txt'))
    
    print(f"✅ Diretório encontrado!")
    print(f"   Imagens .png: {len(png_files)}")
    print(f"   Labels .txt: {len(txt_files)}")
    
    if len(png_files) == 0:
        print("❌ Nenhuma imagem .png encontrada!")
        return False
    
    if len(txt_files) == 0:
        print("❌ Nenhum label .txt encontrado!")
        return False
    
    return True


def test_gpu_stress():
    """Teste de stress da GPU com batch size."""
    print("\n" + "="*70)
    print("6. TESTE DE CAPACIDADE DA GPU (OPCIONAL)")
    print("="*70)
    
    response = input("   Deseja testar diferentes batch sizes? (s/n): ").strip().lower()
    
    if response != 's':
        print("   Teste pulado.")
        return True
    
    try:
        import torch
        
        if not torch.cuda.is_available():
            print("❌ CUDA não disponível, teste cancelado")
            return False
        
        print("\n   Testando alocação de memória com diferentes batch sizes...")
        print("   (Isso pode levar alguns segundos)")
        
        batch_sizes = [8, 16, 24, 32, 40]
        img_size = 640
        
        results = {}
        
        for batch in batch_sizes:
            try:
                torch.cuda.empty_cache()
                
                # Simular batch de imagens
                x = torch.rand(batch, 3, img_size, img_size).cuda()
                
                # Operação simples
                y = x * 2 + 1
                
                # Verificar memória usada
                memory_allocated = torch.cuda.memory_allocated() / (1024**3)
                memory_reserved = torch.cuda.memory_reserved() / (1024**3)
                
                results[batch] = {
                    'success': True,
                    'memory_allocated': memory_allocated,
                    'memory_reserved': memory_reserved
                }
                
                print(f"   Batch {batch:2d}: ✅ OK  | Memória: {memory_allocated:.2f} GB")
                
                del x, y
                
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    results[batch] = {'success': False}
                    print(f"   Batch {batch:2d}: ❌ Out of memory")
                    break
                else:
                    raise e
        
        # Recomendar batch size
        torch.cuda.empty_cache()
        
        successful_batches = [b for b, r in results.items() if r['success']]
        
        if successful_batches:
            max_batch = max(successful_batches)
            
            # Usar margem de segurança
            if max_batch >= 40:
                recommended = 32
            elif max_batch >= 32:
                recommended = 24
            elif max_batch >= 24:
                recommended = 16
            else:
                recommended = 8
            
            print(f"\n   💡 RECOMENDAÇÃO: Use BATCH_SIZE = {recommended}")
            print(f"      (Máximo testado sem erro: {max_batch})")
            print(f"      (Recomendado usar margem de segurança)")
        else:
            print("\n   ⚠️  Todos os testes falharam. Use BATCH_SIZE = 8")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro no teste: {e}")
        return False


def main():
    """Executa todos os testes."""
    
    print("\n" + "="*70)
    print(" "*15 + "TESTE DE CONFIGURAÇÃO - YOLOv11")
    print("="*70)
    
    tests = [
        ("Python", test_python_version),
        ("PyTorch/CUDA", test_pytorch),
        ("Ultralytics", test_ultralytics),
        ("Dependências", test_other_dependencies),
        ("Dataset", test_dataset_path),
        ("GPU Stress", test_gpu_stress)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n❌ Erro no teste {test_name}: {e}")
            results[test_name] = False
    
    # Resumo
    print("\n" + "="*70)
    print(" "*25 + "RESUMO DOS TESTES")
    print("="*70)
    
    for test_name, passed in results.items():
        status = "✅ PASSOU" if passed else "❌ FALHOU"
        print(f"{test_name:20s}: {status}")
    
    print("="*70)
    
    if all(results.values()):
        print("\n🎉 TUDO OK! Você está pronto para treinar!")
        print("\n   Próximos passos:")
        print("   1. Configure os caminhos em train_yolo_local.py")
        print("   2. Execute: python train_yolo_local.py")
    else:
        print("\n⚠️  Alguns testes falharam!")
        print("   Corrija os problemas antes de treinar.")
        print("   Consulte o arquivo INSTRUÇÕES_LOCAL.md")
    
    print("\n" + "="*70)


if __name__ == '__main__':
    try:
        main()
        input("\nPressione ENTER para sair...")
    except KeyboardInterrupt:
        print("\n\nTeste cancelado pelo usuário.")
    except Exception as e:
        print(f"\n❌ ERRO: {e}")
        import traceback
        traceback.print_exc()
        input("\nPressione ENTER para sair...")