import matplotlib.pyplot as plt
from convolution import load_image, apply_convolution
from filters import get_all_filters
from config import TEST_IMAGE_PATH

if __name__ == "__main__":
    gray = load_image(TEST_IMAGE_PATH, gray=True)
    rgb = load_image(TEST_IMAGE_PATH, gray=False)
    
    filters = get_all_filters()
    filter_names = list(filters.keys())
    filter_kernels = list(filters.values())
    
    # Appliquer les filtres
    gray_results = []
    rgb_results = []
    
    print("Traitement en cours...")
    for name, kernel in filters.items():
        print(f"  - {name}")
        gray_results.append(apply_convolution(gray, kernel))
        rgb_results.append(apply_convolution(rgb, kernel))
    
    # Afficher les résultats (Gris)
    plt.figure(figsize=(15, 8))
    for i, (img, name) in enumerate(zip(gray_results, filter_names)):
        plt.subplot(2, 5, i+1)
        plt.imshow(img, cmap='gray')
        plt.title(name, fontsize=8)
        plt.axis('off')
    plt.suptitle("Image Niveaux de Gris - Tous les Filtres", fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # Afficher les résultats (RGB)
    plt.figure(figsize=(15, 8))
    for i, (img, name) in enumerate(zip(rgb_results, filter_names)):
        plt.subplot(2, 5, i+1)
        plt.imshow(img)
        plt.title(name, fontsize=8)
        plt.axis('off')
    plt.suptitle("Image RGB - Tous les Filtres", fontsize=14)
    plt.tight_layout()
    plt.show()
    
    print("Terminé !")