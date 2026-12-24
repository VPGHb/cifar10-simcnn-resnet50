# CIFAR-10 data

[Official dataset](https://www.cs.toronto.edu/~kriz/cifar.html) · [Keras loader](https://keras.io/api/datasets/cifar10/)

Run `tf.keras.datasets.cifar10.load_data()` in the notebook. Keras downloads and caches the archive on first use. Images have shape (32, 32, 3). Labels are integer IDs in the order airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

The standard 50,000 training images supply gradient updates. The 10,000 test images appear in validation_data and evaluate. I report the resulting accuracy as validation accuracy. No separate untouched set remains.

SimCNN uses float32 values divided by 255. ResNet preprocessing changes RGB to BGR and centers each channel with ImageNet means. Apply it to the original float32 pixel scale. The upsampling layer repeats pixels seven times along each axis.

The repository includes one example grid, curves and metrics. The loader supplies the full data separately.
