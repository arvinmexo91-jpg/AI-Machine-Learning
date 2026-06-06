from setuptools import setup, find_packages

setup(
    name='ai-machine-learning',
    version='1.0.0',
    author='arvinmexo91-jpg',
    description='A comprehensive collection of AI and Machine Learning implementations',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/arvinmexo91-jpg/AI-Machine-Learning',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'numpy>=1.21.0',
        'pandas>=1.3.0',
        'scikit-learn>=1.0.0',
        'matplotlib>=3.4.0',
        'seaborn>=0.11.0',
        'tensorflow>=2.8.0',
        'torch>=1.10.0',
        'nltk>=3.6.0',
    ],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
)
