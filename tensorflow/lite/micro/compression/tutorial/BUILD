load("//tensorflow/lite/micro/tools/notebook:notebook.bzl", "tflm_notebook")

package(default_applicable_licenses = ["//:license"])

tflm_notebook(
    name = "mnist_compression_tutorial",
    packages = [
        "matplotlib",
        "setuptools<81",
        "tensorflow",
        "tf-keras",
    ],
    # The test downloads TensorFlow and the MNIST dataset and trains a model,
    # which costs too much to run with the other tests.
    test_tags = ["manual"],
)
