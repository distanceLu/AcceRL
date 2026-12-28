from setuptools import find_packages, setup


setup(
    packages=["accerl", *("accerl." + name for name in find_packages("src"))],
    package_dir={"accerl": "src"},
)
