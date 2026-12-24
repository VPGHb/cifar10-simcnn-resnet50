# What changed when I reduced the learning rate?

I started the second ResNet from fresh ImageNet weights and reduced the SGD rate from 0.01 to 0.001. I wanted to see whether smaller updates would preserve useful pretrained features. Continuing from the baseline’s final weights would have given the second model another 25 epochs of training.

## Where the curves separate

| Run history | Epoch of lowest validation loss | Minimum | Final |
|---|---:|---:|---:|
| [SimCNN](results/simcnn.csv) | 19 | 0.93783 | 0.97048 |
| [Baseline](results/resnet50_baseline.csv) | 2 | 0.15147 | 0.20348 |
| [Custom](results/resnet50_custom.csv) | 9 | 0.17228 | 0.20114 |

Row one after each CSV header is epoch one. I found the minimum of val_loss across all 25 rows. These are retrospective observations. The reported models used the final weights.

The baseline already got 95.24% right at epoch 2. By epoch 25 that increased to 95.83% while training accuracy reached 100%. Validation loss went up over the same interval. This is consistent with overfitting. Confident mistakes could explain part of the increase, but the histories alone cannot identify those images.

## What the smaller network costs

SimCNN has 122,570 parameters. ResNet50 with my classifier has 26,215,818, roughly 214 times as many. Repeating pixels also increases the spatial area by 49 times without adding detail. The extra computation bought higher accuracy in these runs. For a small device I would measure inference latency and memory before choosing a model.

## A follow-up I would run

I would repeat both rates across matching seeds with an independent validation split. I would compare the best validation checkpoint with the final checkpoint, then inspect per-class recall and the most common confusions on held-out images. The notebook includes the diagnostics for that analysis.
