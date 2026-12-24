# Comparing SimCNN and ResNet50 on CIFAR-10

I wanted to see how far I could get with a small CNN trained from scratch and how much would change if I started with a network that had already seen ImageNet images. I also wanted to know whether taking smaller steps when updating ResNet50 would help.

The baseline ResNet50 finished at **95.83% validation accuracy**. What surprised me was that its lowest validation loss came just two epochs into a 25-epoch run.

![One training example from each of the ten CIFAR-10 classes](figures/cifar10_examples.png)

## Data and tools

CIFAR-10 contains 60,000 RGB images across ten categories. I trained on 50,000 and used the other 10,000 for validation throughout training and for the final evaluation. That reuse matters when interpreting these scores. [Dataset and split details](DATA.md)

I used Python, TensorFlow, Keras and Google Colab with a Tesla T4. The notebook uses pandas and Matplotlib for the learning curves and scikit-learn for additional evaluation.

## How I trained the models

I scaled the small CNN’s pixels to [0, 1]. For both ResNet50 runs I used the Keras ResNet preprocessing function and enlarged the images from 32 × 32 to 224 × 224 inside the model. Both backbones remained trainable.

```mermaid
flowchart TD
 A["32 × 32 RGB image"] --> B["SimCNN · pixels / 255"]
 B --> C["Conv 32 → Pool → Conv 64 → Pool → Conv 64"]
 C --> D["Flatten → Dense 64 → 10 logits"]
 A --> E["ResNet preprocessing → 7× upsampling"]
 E --> F["ImageNet ResNet50 without its classifier"]
 F --> G["Global average pooling → Flatten"]
 G --> H["Dense 1024 → Dense 512 → 10 softmax probabilities"]
```

Each run used SGD without momentum, 32 images per batch and 25 epochs. I used sparse categorical cross-entropy with integer labels. SimCNN returns raw scores, so its loss uses `from_logits=True`. Both ResNet heads apply softmax.

## Results at epoch 25

| Model | SGD rate | Train accuracy | Validation accuracy | Train loss | Validation loss |
|---|---:|---:|---:|---:|---:|
| SimCNN | 0.01 | 81.33% | 69.33% | 0.55079 | 0.97048 |
| ResNet50 baseline | 0.01 | 100.00% | 95.83% | 0.00005 | 0.20348 |
| ResNet50 custom | 0.001 | 99.92% | 95.00% | 0.00517 | 0.20114 |

[Full precision results](results/summary.csv) · [How I interpreted the curves](CASE_STUDY.md)

### SimCNN
![SimCNN training and validation curves](figures/simcnn.png)

### ResNet50 at 0.01
![Baseline training and validation curves](figures/resnet50_baseline.png)

### ResNet50 at 0.001
![Lower learning rate training and validation curves](figures/resnet50_custom.png)

## What I learned

I would have picked the baseline right away if I had only looked at the number of correct predictions. But the lower learning rate finished with slightly lower loss. Accuracy counts correct decisions. Cross-entropy also accounts for how much probability the model assigned to the correct class. I learned to look at both before deciding which run I preferred.

I only have one completed run per setting. The two architectures differ in size, preprocessing and initialization, so the 26.50 percentage point gap cannot tell me how much pretraining alone contributed. Next I would reserve a validation set from the training data, select checkpoints using that set and evaluate once on untouched test images.

## Run the project

1. Download [experiment.ipynb](experiment.ipynb) and upload it to Google Colab. Select a GPU runtime.
2. Check the dependencies in [requirements.txt](requirements.txt). For a local Jupyter environment, run `python -m pip install -r requirements.txt` before opening the notebook.
3. Run setup and any complete model section. Keras downloads the data and, for ResNet50, the pretrained weights. Each section starts a fresh model.
4. Save `runs/` before disconnecting. The new evaluation cells write a confusion matrix, precision, recall, F1 and example predictions including mistakes. The original exports contained aggregate metrics only. These additional outputs belong to your new run.

## References and code origins

I adapted Kiran Balagani’s supplied `simcnn.py` and `resnetk.py` examples. My SimCNN version omits batch normalization. I used AI assistance to organize the experiments, code and documentation.

- [CIFAR-10, Krizhevsky, Nair and Hinton](https://www.cs.toronto.edu/~kriz/cifar.html)
- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [Mukti and Biswas, Transfer Learning Based Plant Diseases Detection Using ResNet50](https://doi.org/10.1109/EICT48899.2019.9068805)
- [Keras ResNet models](https://keras.io/api/applications/resnet/)
