# DeepHRF

<div align="center">
<img src="https://github.com/Xiaqiong-Fan/DeepHRF/blob/main/figure%201.jpg" width=603 />
</div>


The quality of tobacco leaves is graded today manually by experienced graders in a time-consuming and labor-intensive process. 
DeepHRF was proposed to automate the grading of tobacco leaves using hyperspectral images (HSI) and RGB images. 
The network consists of two branches: the HSI branch which extracts spectral-spatial features, and the RGB branch which 
extracts spatial features. The two branches are connected by a cross-attention mechanism which updates the HSI features 
using the RGB features. To classify each tobacco leaf, the class probabilities of all its constituent patches are averaged 
and the class with the highest average probability is chosen as the final classification result.

# Installation
## Install Python

Python 3.9 is recommended.

[python](https://www.python.org)


## Install dependent packages

**1.Numpy**

pip install numpy

**2.Scipy**

pip install Scipy

**3.Matplotlib**

pip install Matplotlib

# Clone the repo and run it directlyhttps://github.com/Xiaqiong-Fan/DeepHRF

[git clone at：https://github.com/Xiaqiong-Fan/DeepHRF](https://github.com/Xiaqiong-Fan/DeepHRF) 


# Contact

Xiaqiong Fan: fxq@haut.edu.cn
