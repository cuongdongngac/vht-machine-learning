---
title: "Chương 29: Multi-class support vector machine"
description: "Chương 29: Multi-class support vector machine — mở rộng SVM cho bài toán phân lớp đa lớp, bộ dữ liệu CIFAR10, bias trick, hàm mất mát hinge loss tổng quát, regularization, vectorization, mini-batch gradient descent và minh họa nghiệm."
---

# Chương 29: Multi-class support vector machine

## 29.1 Giới thiệu {#gioi-thieu}

### 29.1.1 Từ Binary classification tới multi-class classification

Các phương pháp support vector machine đã đề cập (hard-margin, soft-margin, kernel) đều được xây dựng nhằm giải quyết bài toán *binary classification*, tức bài toán phân lớp với chỉ hai lớp dữ liệu ($C = 2$). Một cách tự nhiên để mở rộng các mô hình này áp dụng cho các bài toán *multi-class classification*, tức có nhiều lớp dữ liệu khác nhau ($C > 2$), là sử dụng nhiều *binary classifier* và các kỹ thuật như *one-vs-one* hoặc *one-vs-rest*. Cách làm này có những hạn chế như đã trình bày trong Chương 14.

*Softmax regression* (xem Chương 15), là một phương pháp tổng quát của *logistic regression*, được sử dụng phổ biến nhất trong các mô hình phân lớp hiện nay. Về cơ bản, thuật toán huấn luyện softmax regression đi tìm ma trận hệ số $\mathbf{W} \in \mathbb{R}^{d \times C}$ và vector bias $\mathbf{b} \in \mathbb{R}^C$ sao cho với một điểm dữ liệu được mô tả bởi một vector đặc trưng $d$ chiều, vector $\mathbf{z} = \mathbf{W}^T\mathbf{x} + \mathbf{b}$ có thành phần lớn nhất nằm ở chỉ số tương ứng với nhãn chính xác của $\mathbf{x}$. Vector $\mathbf{z}$, còn được gọi là *score vector*, tiếp tục được đưa qua hàm *softmax* để ước lượng xác suất để điểm dữ liệu $\mathbf{x}$ rơi vào mỗi lớp.

Trong chương này, chúng ta sẽ thảo luận một phương pháp phổ biến khác cũng được dùng cho các bài toán *multi-class classification* có tên là *multi-class SVM*. Trong đó, ta cũng phải đi tìm ma trận hệ số $\mathbf{W}$ và vector bias $\mathbf{b}$ sao cho với một điểm dữ liệu $\mathbf{x}$, vector $\mathbf{W}^T\mathbf{x} + \mathbf{b}$ cũng có thành phần cao nhất tại chỉ số tương ứng với nhãn của $\mathbf{x}$. Tuy nhiên, hàm mất mát để *ép* việc này xảy ra trên tập huấn luyện được xây dựng dựa trên hàm *hinge loss* (của softmax regression là *cross entropy loss*). Thuật toán tối ưu hàm mất mát này của *multi-class SVM* cũng dựa trên gradient descent. Và *multi-class SVM* cũng có thể được tích hợp vào layer cuối cùng của các neural network để tạo ra một bộ phân lớp khá hiệu quả.

Trong chương này, chúng ta sẽ tìm hiểu *multi-class SVM* thông qua một ví dụ về bài toán phân loại các bức ảnh thuộc 10 lớp khác nhau trong bộ cơ sở dữ liệu CIFAR10 (<https://goo.gl/9KKbQu>).

### 29.1.2 Bộ cơ sở dữ liệu CIFAR10

Bộ cơ sở dữ liệu CIFAR10 gồm 60000 ảnh khác nhau thuộc 10 lớp dữ liệu: *plane, car, bird, cat, deer, dog, frog, horse, ship, và truck*. Mỗi bức ảnh có kích thước $32 \times 32$ pixel. Một vài ví dụ cho mỗi lớp được cho trong <FigRef figs="29.1">Hình 29.1</FigRef>. Tập huấn luyện bao gồm 50000 bức ảnh, tập kiểm thử bao gồm 10000 ảnh còn lại. Trong số 50000 ảnh huấn luyện, 1000 ảnh sẽ được lấy ra ngẫu nhiên để làm tập validation. Đây là một bộ cơ sở dữ liệu tương đối khó vì kích thước của các bức ảnh là nhỏ và các bức ảnh trong cùng một lớp biến đổi rất nhiều về màu sắc, hình dáng, kích thước. Thuật toán tốt nhất hiện nay cho bài toán này đã đạt được độ chính xác trên 96% (<https://goo.gl/w1sgK4>), sử dụng một *convolutional neural network* nhiều layer kết hợp với *softmax regression* ở layer cuối cùng. Trong chương này, chúng ta sẽ sử dụng một mô hình neural network đơn giản không có hidden layer nào và layer cuối cùng là một multi-class SVM để giải quyết bài toán. Độ chính xác đạt được là khoảng 40%, nhưng cũng là đã rất ấn tượng. Chúng ta cùng phân tích multi-class SVM và lập trình mà không sử dụng một thư viện đặc biệt nào ngoài numpy. Bài toán này cũng như nội dung chính của chương được lấy từ Lecture notes *Linear Classifier II – CS231n 2016* (<https://goo.gl/y3QsDP>) và *Assignment #1 – CS231n 2016* (<https://goo.gl/1Qh84b>).

<figure id="fig-29-1">
  <img src="/figures/ch29/fig-29-1.jpg" alt="Hình 29.1 Ví dụ về các bức ảnh trong 10 lớp của bộ dữ liệu CIFAR10">
  <figcaption><strong>Hình 29.1:</strong> Ví dụ về các bức ảnh trong 10 lớp của bộ dữ liệu CIFAR10.</figcaption>
</figure>

Trước khi đi vào mục xây dựng và tối ưu hàm mất mát cho multi-class SVM, chúng ta cần làm một chút *feature engineering* để tạo ra vector đặc trưng cho mỗi ảnh. Cách làm này có thể được sử dụng kèm với các bộ phân lớp khác, không nhất thiết là chỉ multi-class SVM.

### 29.1.3 Xây dựng vector đặc trưng

Chúng ta sẽ sử dụng phương pháp *feature engineering* đơn giản nhất: lấy trực tiếp tất cả các pixel trong mỗi ảnh và thêm một chút *chuẩn hoá dữ liệu* (*data normalization*).

- Mỗi ảnh *màu* của CIFAR-10 đã có kích thước giống nhau $32 \times 32$ pixel, vì vậy việc đầu tiên chúng ta cần làm là *kéo dài* mỗi trong ba channel Red, Green, Blue của bức ảnh ra thành một vector có kích thước là $3 \times 32 \times 32 = 3072$.
- Vì mỗi pixel có giá trị là một số tự nhiên từ 0 đến 255 nên chúng ta cần một chút chuẩn hóa dữ liệu. Trong Machine Learning, một cách đơn giản nhất để chuẩn hóa dữ liệu là **center data**, tức làm cho mỗi feature có trung bình cộng bằng 0. Một cách đơn giản để làm việc này là ta tính trung bình cộng của tất cả các ảnh trong tập training để được *ảnh trung bình*, sau đó trừ từ tất cả các ảnh đi *ảnh trung bình* này. Tương tự, ta cũng dùng *ảnh trung bình* này để chuẩn hoá dữ liệu trong *validation set* và *test set*.

### 29.1.4 Bias trick

Thông thường, với một ma trận hệ số $\mathbf{W} \in \mathbb{R}^{d \times C}$, một đầu vào $\mathbf{x} \in \mathbb{R}^d$ và vector bias $\mathbf{b} \in \mathbb{R}^C$, chúng ta có thể tính được đầu ra của layer này là:

$$f(\mathbf{x}, \mathbf{W}, \mathbf{b}) = \mathbf{W}^T\mathbf{x} + \mathbf{b} \tag{29.1}$$

Để cho biểu thức trên đơn giản hơn, ta có thể thêm một phần tử bằng 1 vào cuối của $\mathbf{x}$ và *ghép* vector $\mathbf{b}$ vào ma trận $\mathbf{W}$ như ví dụ trong <FigRef figs="29.2">Hình 29.2</FigRef>. Bây giờ thì ta chỉ còn một biến dữ liệu là $\mathbf{W}$ thay vì hai biến dữ liệu như trước. Từ giờ trở đi, khi viết $\mathbf{W}$ và $\mathbf{x}$, chúng ta ngầm hiểu là biến mới và dữ liệu mới như ở phần bên phải của <FigRef figs="29.2">Hình 29.2</FigRef>.

<figure id="fig-29-2">
  <img src="/figures/ch29/fig-29-2.jpg" alt="Hình 29.2 Bias trick">
  <figcaption><strong>Hình 29.2:</strong> Bias trick.</figcaption>
</figure>

Tiếp theo, chúng ta viết chương trình lấy dữ liệu từ tập CIFAR10, chuẩn hoá dữ liệu và thêm đặc trưng bằng 1 vào cuối mỗi vector. Đồng thời, 1000 dữ liệu từ tập huấn luyện cũng được tách ra làm tập validation.

```python
from __future__ import print_function
import numpy as np
# need cs231 folder from https://goo.gl/cgJgcG
from cs231n.data_utils import load_CIFAR10

# Load CIFAR 10 dataset
cifar10_dir = 'cs231n/datasets/cifar-10-batches-py'
X_train, y_train, X_test, y_test = load_CIFAR10(cifar10_dir)

# Extract a validation from X_train
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size= 1000)

# mean image of all training images
img_mean = np.mean(X_train, axis = 0)

def feature_engineering(X):
    X -= img_mean # zero-centered
    N = X.shape[0] # number of data point
    X = X.reshape(N, -1) # vectorizetion
    return np.concatenate((X, np.ones((N, 1))), axis = 1) # bias trick

X_train = feature_engineering(X_train)
X_val   = feature_engineering(X_val)
X_test  = feature_engineering(X_test)
print('X_train shape = ', X_train.shape)
print('X_val   shape = ', X_val.shape)
print('X_test  shape = ', X_test.shape)
```

*Kết quả:*

```text
X_train shape =  (49000, 3073)
X_val   shape =  (1000, 3073)
X_test  shape =  (10000, 3073)
```

## 29.2 Xây dựng hàm mất mát {#xay-dung-ham-mat-mat}

### 29.2.1 Hinge loss tổng quát cho multi-class SVM

Trong multi-class SVM, khi kiểm thử, nhãn của một điểm dữ liệu mới được xác định bởi thành phần có giá trị lớn nhất trong score vector $\mathbf{z} = \mathbf{W}^T\mathbf{x}$ (xem <FigRef figs="29.3">Hình 29.3</FigRef>). Điều này giống với softmax regression. Softmax regression sử dụng *cross-entropy loss* để *ép* hai vector xác suất bằng nhau, tức ép phần tử tương ứng với *nhãn đúng (correct class)* trong vector xác suất gần với 1, đồng thời khiến các phần tử còn lại trong vector đó gần với 0. Nói cách khác, cách làm này khiến cho phần tử tương ứng với *correct class* càng lớn hơn các phần tử còn lại càng tốt. Trong khi đó, multi-class SVM sử dụng một *chiến thuật* khác cho *mục đích tương tự* dựa trên *score vector*. Điểm khác biệt là multi-class SVM xây dựng hàm mất mát dựa trên định nghĩa của *biên an toàn*, giống như trong hard/soft-margin SVM với hai lớp dữ liệu. Multi-class SVM *ép* thành phần ứng với *correct class* của *score vector* lớn hơn các phần tử khác, không những thế, nó còn lớn hơn một đại lượng $\Delta > 0$ gọi là *biên an toàn*, như được mô tả trong <FigRef figs="29.4">Hình 29.4</FigRef>.

<figure id="fig-29-3">
  <img src="/figures/ch29/fig-29-3.jpg" alt="Hình 29.3 Ví dụ về cách tính score vector">
  <figcaption><strong>Hình 29.3:</strong> Ví dụ về cách tính score vector. Khi test, nhãn của dữ liệu được xác định dựa trên class có score cao nhất.</figcaption>
</figure>

Nếu score tương ứng với *correct class* lớn hơn các score khác một khoảng bằng một *biên an toàn* $\Delta$ thì *không có mất mát nào xảy ra*, tức sự mất mát bằng 0. Nói cách khác, những score nằm ở bên trái điểm $\times$ màu đỏ không gây ra mất mát nào. Ngược lại, các điểm có score nằm phía phải của điểm $\times$ sẽ bị *xử phạt*, và càng vi phạm nhiều sẽ bị xử lý ở mức càng cao.

<figure id="fig-29-4">
  <img src="/figures/ch29/fig-29-4.jpg" alt="Hình 29.4 Mô tả hinge loss trong multi-class SVM">
  <figcaption><strong>Hình 29.4:</strong> Mô tả hinge loss trong multi-class SVM. Multi-class SVM <em>ép</em> score của <em>correct class</em>, được minh hoạ bởi điểm màu lam, cao hơn các score khác, minh hoạ bởi các điểm màu lục, một khoảng cách an toàn <em>Δ</em> là đoạn màu đỏ. Những score khác nằm trong vùng an toàn (phía trái của điểm × màu đỏ) sẽ không gây ra mất mát gì, những scores nằm trong hoặc bên phải vùng màu đỏ đã <em>vi phạm</em> quy tắc và cần được <em>xử phạt</em>.</figcaption>
</figure>

Để mô tả các mức vi phạm này dưới dạng toán học, trước hết ta giả sử rằng các thành phần của score vector được đánh số thứ tự từ 1. Các lớp dữ liệu cũng được đánh số thứ tự từ 1. Giả sử rằng điểm dữ liệu $\mathbf{x}$ đang xét thuộc class $y$ và score vector của nó là vector $\mathbf{z} = \mathbf{W}^T\mathbf{x}$. Như vậy, score của *correct class* là $z_y$, score của các lớp khác là các $z_i, i \ne y$. Trong <FigRef figs="29.4">Hình 29.4</FigRef>, các score $z_i$ nằm trong vùng an toàn và $z_j$ trong vùng vi phạm. Với mỗi score $z_i$ trong vùng an toàn, *loss* bằng 0. Với mỗi score $z_j$ vượt quá điểm an toàn (điểm $\times$), *loss* do nó gây ra được tính bằng lượng vượt quá so với điểm $\times$ đó, đại lượng này có thể tính được là $z_j - (z_y - \Delta) = \Delta - z_y + z_j$.

Tóm lại, với một score $z_j, j \ne y$, *loss* do nó gây ra có thể được viết gọn thành

$$\max(0, \Delta - z_y + z_j) = \max(0, \Delta - \mathbf{w}_y^T\mathbf{x} + \mathbf{w}_j^T\mathbf{x}) \tag{29.2}$$

trong đó $\mathbf{w}_j$ là *cột* thứ $j$ của ma trận hệ số $\mathbf{W}$. Như vậy, với một điểm dữ liệu $\mathbf{x}_n, n = 1, 2, \dots, N$ với nhãn $y_n$, tổng cộng *loss* do nó gây ra là

$$\mathcal{L}_n = \sum_{j \ne y_n} \max(0, \Delta - z_{y_n}^n + z_j^n)$$

với $\mathbf{z}^n = \mathbf{W}^T\mathbf{x}_n = [z_1^n, z_2^n, \dots, z_C^n]^T \in \mathbb{R}^{C \times 1}$ là score vector tương ứng với điểm dữ liệu $\mathbf{x}_n$. Với toàn bộ các điểm dữ liệu $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_N]$, *loss* được định nghĩa là

$$\mathcal{L}(\mathbf{X}, \mathbf{y}, \mathbf{W}) = \frac{1}{N} \sum_{n=1}^{N} \sum_{j \ne y_n} \max(0, \Delta - z_{y_n}^n + z_j^n) \tag{29.3}$$

với $\mathbf{y} = [y_1, y_2, \dots, y_N]$ là vector chứa *correct class* của toàn bộ các điểm trong training set.

### 29.2.2 Regularization

Điều gì sẽ xảy ra nếu nghiệm tìm được $\mathbf{W}$ là một nghiệm *hoàn hảo*, tức không có score nào *vi phạm* và hàm mất mát (29.3) đạt giá trị bằng 0? Nói cách khác,

$$\Delta - z_{y_n}^n + z_j^n \le 0 \Leftrightarrow \Delta \le \mathbf{w}_{y_n}^T\mathbf{x}_n - \mathbf{w}_j^T\mathbf{x}_n \quad \forall n = 1, 2, \dots, N;\; j = 1, 2, \dots, C;\; j \ne y_n$$

Điều này có nghĩa là $k\mathbf{W}$ cũng là một nghiệm của bài toán với $k > 1$ bất kỳ. Việc bài toán có vô số nghiệm và có những nghiệm có những phần tử tiến tới vô cùng khiến cho bài toán rất *không ổn định (unstable)* khi tối ưu. Một phương pháp quen thuộc để tránh hiện tượng này là cộng thêm số hạng *regularization* vào hàm mất mát. Số hạng này giúp *ngăn chặn* việc các hệ số của $\mathbf{W}$ trở nên quá lớn. Và để cho hàm mất mát vẫn có đạo hàm đơn giản, chúng ta lại sử dụng $l_2$ regularization

$$\mathcal{L}(\mathbf{X}, \mathbf{y}, \mathbf{W}) = \underbrace{\frac{1}{N} \sum_{n=1}^{N} \sum_{j \ne y_n} \max(0, \Delta - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n)}_{\text{data loss}} + \underbrace{\frac{\lambda}{2}\|\mathbf{W}\|_F^2}_{\text{regularization loss}} \tag{29.4}$$

với $\lambda$ là một giá trị dương giúp cân bằng giữa *data loss* và *regularization loss*, thường được chọn bằng cross-validation.

### 29.2.3 Hàm mất mát của multi-class SVM

Có hai *hyperparameter* trong hàm mất mát (29.4) là $\Delta$ và $\lambda$, câu hỏi đặt ra là làm thế nào để chọn ra cặp giá trị hợp lý nhất cho từng bài toán. Liệu chúng ta có cần làm cross-validation cho từng giá trị không? Trên thực tế, người ta nhận thấy rằng $\Delta$ có thể được chọn bằng 1 mà không ảnh hưởng nhiều tới chất lượng của nghiệm (<https://goo.gl/NSyfQi>). Từ đó, hàm mất mát cuối cùng cho multi-class SVM có dạng

$$\mathcal{L}(\mathbf{X}, \mathbf{y}, \mathbf{W}) = \frac{1}{N} \sum_{n=1}^{N} \sum_{j \ne y_n} \max(0, 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n) + \frac{\lambda}{2}\|\mathbf{W}\|_F^2 \tag{29.5}$$

Một lần nữa, chúng ta có thể dùng gradient descent để tìm nghiệm cho bài toán tối ưu không ràng buộc này. Việc này sẽ được thảo luận kỹ trong Mục 29.3.

### 29.2.4 Soft-margin SVM là một trường hợp đặc biệt của multi-class SVM

Điều này có thể được nhận ra bằng cách xét từng điểm dữ liệu. Trong (29.5), nếu số lớp dữ liệu $C = 2$, tạm bỏ qua *regularization loss*, hàm mất mát tại mỗi điểm dữ liệu trở thành

$$\mathcal{L}_n = \sum_{j \ne y_n} \max(0, 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n) \tag{29.6}$$

Xét hai trường hợp:

- $y_n = 1 \Rightarrow \mathcal{L}_n = \max(0, 1 - \mathbf{w}_1^T\mathbf{x}_n + \mathbf{w}_2^T\mathbf{x}_n) = \max(0, 1 - (1)(\mathbf{w}_1 - \mathbf{w}_2)^T\mathbf{x}_n)$
- $y_n = 2 \Rightarrow \mathcal{L}_n = \max(0, 1 - \mathbf{w}_2^T\mathbf{x}_n + \mathbf{w}_1^T\mathbf{x}_n) = \max(0, 1 - (-1)(\mathbf{w}_1 - \mathbf{w}_2)^T\mathbf{x}_n)$

Nếu ta thay $y_n = -1$ cho dữ liệu thuộc lớp có nhãn bằng 2, và đặt $\bar{\mathbf{w}} = \mathbf{w}_1 - \mathbf{w}_2$, hai trường hợp trên có thể được viết gọn thành

$$\mathcal{L}_n = \max(0, 1 - y_n\bar{\mathbf{w}}^T\mathbf{x}_n)$$

Đây chính là hinge loss cho soft-margin SVM.

## 29.3 Tính toán hàm mất mát và đạo hàm của nó {#tinh-toan-ham-mat-mat-va-dao-ham}

Vì hàm mất mát của multi-class SVM *hơi phức tạp một chút*, đạo hàm của nó theo $\mathbf{W}$ cũng khó có thể được suy ra dễ dàng. Chúng ta cần kiểm tra liệu đạo hàm tính được có thực sự chính xác không trước khi thực hiện gradient descent. Phương pháp quen thuộc được sử dụng là tính *numerical gradient descent*. Để thực hiện phương pháp này, chúng ta cũng cần tính giá trị của hàm mất mát tại một điểm $\mathbf{W}$ bất kỳ.

Việc tính toán giá trị của hàm mất mát và đạo hàm của nó tại $\mathbf{W}$ bất kỳ không những cần sự chính xác mà còn cần được thực hiện một cách hiệu quả. Để đạt được việc này, chúng ta sẽ làm từng bước một. Bước thứ nhất là đảm bảo rằng các tính toán là *chính xác*, dù cách tính có thể rất chậm. Bước thứ hai, ta phải đảm bảo có một cách tính *hiệu quả* để thuật toán chạy nhanh hơn. Hai bước này nên được thực hiện trên một lượng dữ liệu nhỏ để có thể nhanh chóng thấy được kết quả. Việc tính *numerical gradient* trên dữ liệu lớn thường tốn rất nhiều thời gian. Các quy tắc này cũng được áp dụng với các bài toán tối ưu khác có sử dụng đạo hàm trong quá trình tìm nghiệm.

Hai mục tiếp theo sẽ mô tả hai bước đã nêu ở trên.

### 29.3.1 Tính hàm mất mát và đạo hàm một cách chính xác

Dưới đây là cách tính đơn giản cho hàm mất mát và đạo hàm trong (29.5) với hai vòng `for`. Chú ý thành phần *regularization*.

```python
def svm_loss_naive(W, X, y, reg):
    ''' calculate loss and gradient of the loss function at W. Naive way
    W: 2d numpy array of shape (d, C). The weight matrix.
    X: 2d numpy array of shape (N, d). The training data
    y: 1d numpy array of shape (N,). The training label
    reg: a positive number. The regularization parameter
    '''
    d, C, N = W.shape, X.shape[0] # data dim, number of classes, number of points
    loss = 0
    dW = np.zeros_like(W)
    for n in xrange(N):
        xn = X[n]
        score = xn.dot(W)
        for j in xrange(C):
            if j == y[n]:
                continue
            margin = 1 - score[y[n]] + score[j]
            if margin > 0:
                loss += margin
                dW[:, j] += xn
                dW[:, y[n]] -= xn

    loss /= N
    loss += 0.5*reg*np.sum(W * W)
    dW /= N
    dW += reg*W
    return loss, dW

# random, small data
d, C, N = 100, 3, 300
reg = .1
W_rand = np.random.randn(d, C)
X_rand = np.random.randn(N, d)
y_rand = np.random.randint(0, C, N)

# sanity check
print('Loss with reg = 0  :', svm_loss_naive(W_rand, X_rand, y_rand, 0)[0])
print('Loss with reg = 0.1:',svm_loss_naive(W_rand, X_rand, y_rand, .1)[0])
```

*Kết quả:*

```text
Loss with reg = 0  : 12.5026818221
Loss with reg = 0.1: 27.7805360552
```

Cách tính với hai vòng `for` lồng nhau như trên mô tả lại chính xác biểu thức (29.5) nên sai sót, nếu có, có thể được kiểm tra và sửa lại dễ dàng. Việc kiểm tra ở cuối cho cái nhìn ban đầu về hàm mất mát: dương và không có *regularization* sẽ có *loss* tổng cộng nhỏ hơn.

Cách tính đạo hàm cho phần *data loss* phía trên dựa trên nhận xét sau đây:

$$\nabla_{\mathbf{w}_{y_n}} \max(0, 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n) = \begin{cases} 0 & \text{nếu } 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n < 0 \\ -\mathbf{x}_n & \text{nếu } 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n > 0 \end{cases} \tag{29.7}$$

$$\nabla_{\mathbf{w}_j} \max(0, 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n) = \begin{cases} 0 & \text{nếu } 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n < 0 \\ \mathbf{x}_n & \text{nếu } 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n > 0 \end{cases} \tag{29.8}$$

Rõ ràng là các đạo hàm này không xác định tại các điểm mà $1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n = 0$. Tuy nhiên, khi thực hành, ta có thể giả sử rằng tại 0, các đạo hàm này cũng bằng 0.

Để kiểm tra lại cách tính đạo hàm như trên dựa vào (29.7) và (29.8) có chính xác không, chúng ta cần làm một bước quen thuộc là so sánh nó với *numerical gradient*. Nếu sự sai khác là nhỏ, nhỏ hơn `1e-7` thì ta có thể coi là *gradient* tính được là chính xác. Bạn đọc có thể tự coi đây như một bài tập nhỏ.

Khi sự khác nhau giữa hai cách tính đạo hàm là nhỏ, chúng ta có thể yên tâm khi nói rằng cách tính *gradient* đã thỏa mãn sự *chính xác*, chúng ta cần tính nó một cách *hiệu quả* nữa.

### 29.3.2 Tính hàm mất mát và đạo hàm một cách hiệu quả

Các cách tính hiệu quả thường không chứa các vòng `for` mà được viết gọn lại dưới dạng ma trận và vector (*vectorization*). Để dễ hình dung, chúng ta cùng quan sát <FigRef figs="29.5">Hình 29.5</FigRef>. Ở đây, chúng ta tạm quên phần *regularization loss* đi vì cả *loss* và đạo hàm của phần này đều có cách tính đơn giản. Với phần *data loss*, chúng ta cũng bỏ qua hệ số $\frac{1}{N}$.

<figure id="fig-29-5">
  <img src="/figures/ch29/fig-29-5.jpg" alt="Hình 29.5 Mô phỏng cách tính giá trị và đạo hàm của hàm mất mát trong multi-class SVM">
  <figcaption><strong>Hình 29.5:</strong> Mô phỏng cách tính giá trị và đạo hàm của hàm mất mát trong multi-class SVM.</figcaption>
</figure>

Giả sử rằng có bốn lớp dữ liệu và mini-batch $\mathbf{X}$ gồm có ba điểm dữ liệu $\mathbf{X} = [\mathbf{x}_1\;\mathbf{x}_2\;\mathbf{x}_3]$. Ba điểm này lần lượt thuộc vào các lớp 1, 3, 2 (vector $\mathbf{y}$). Các ô có nền màu đỏ nhạt ở mỗi cột tương ứng với *correct class* của điểm dữ liệu của cột đó. Các bước tính *loss* và *gradient* có thể được hình dung như sau:

- **Bước 1:** Tính *score matrix* $\mathbf{Z} = \mathbf{W}^T\mathbf{X}$.
- **Bước 2:** Với mỗi ô, tính $\max(0, 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \mathbf{w}_j^T\mathbf{x}_n)$. Chú ý rằng ta không cần tính các ô có nền màu đỏ nhạt và có thể coi chúng bằng 0 vì biểu thức *data loss* không chứa thành phần $j = y_n$. Sau khi tính được giá trị của từng ô, ta chỉ quan tâm tới các ô có giá trị lớn hơn 0 - là các ô được tô nền màu xanh lục. Lấy tổng của tất cả các phần tử ở các ô xanh lục, ta sẽ được *data loss*. Ví dụ, nhìn vào ma trận màu ở giữa, giá trị ở hàng thứ hai, cột thứ nhất bằng $\max(0, 1 - 2 + 1.5) = \max(0, .5) = .5$. Giá trị ở hàng thứ ba, cột thứ nhất bằng $\max(0, 1 - 2 + (-0.2)) = \max(0, -1.2) = 0$. Giá trị ở hàng thứ tư, cột thứ nhất bằng $\max(0, 1 - 2 + 1.7) = 0.7$. Tương tự như thế với các cột còn lại.
- **Bước 3:** Theo công thức (29.7) và (29.8), với ô màu lục ở hàng thứ hai, cột thứ nhất (ứng với điểm dữ liệu $\mathbf{x}_1$), đạo hàm theo vector hệ số $\mathbf{w}_2$ sẽ được cộng thêm một lượng $\mathbf{x}_1$ và đạo hàm theo vector hệ số $\mathbf{w}_1$ sẽ bị trừ đi một lượng $\mathbf{x}_1$. Như vậy, trong cột thứ nhất, có bao nhiêu ô màu lục thì có bấy nhiêu lần đạo hàm của $\mathbf{w}_1$ bị trừ đi một lượng $\mathbf{x}_1$. Xét ma trận màu bên phải, giá trị ở ô trong hàng thứ $i$, cột thứ $j$ là hệ số của đạo hàm theo $\mathbf{w}_i$ gây ra bởi điểm dữ liệu $\mathbf{x}_j$. Tất cả các ô màu lục đều có giá trị bằng 1. Ô màu đỏ ở cột thứ nhất phải bằng -2 vì cột đó có hai ô màu lục. Tương tự với các ô màu lục và đỏ còn lại.
- **Bước 4:** Bây giờ cộng theo các hàng, ta sẽ được đạo hàm theo hệ số của lớp tương ứng.

Trong đoạn code dưới đây, `correct_class_score` chính là tập hợp các giá trị trong các ô màu đỏ ở khối thứ nhất.

```python
# more efficient way to compute loss and grad
def svm_loss_vectorized(W, X, y, reg):
    d, C = W.shape
    N = X.shape[0]
    loss = 0
    dW = np.zeros_like(W)

    Z = X.dot(W) # shape of (N, C)
    id0 = np.arange(Z.shape[0])
    correct_class_score = Z[id0, y].reshape(N, 1) # shape of (N, 1)
    margins = np.maximum(0, Z - correct_class_score + 1) # shape of (N, C)
    margins[id0, y] = 0
    loss = np.sum(margins)
    loss /= N
    loss += 0.5 * reg * np.sum(W * W)

    F = (margins > 0).astype(int)# shape of (N, C)
    F[np.arange(F.shape[0]), y] = np.sum(-F, axis = 1)
    dW = X.T.dot(F)/N + reg*W
    return loss, dW
```

Đoạn code phía trên không chứa vòng `for` nào. Để kiểm tra tính chính xác và hiệu quả của hàm này, chúng ta cần kiểm chứng ba điều. (i) Giá trị hàm mất mát đã chính xác chưa. (ii) Giá trị đạo hàm đã chính xác chưa. (iii) Cách tính đã thực sự hiệu quả chưa. Ba điều này có thể được kiểm chứng thông qua đoạn code dưới đây.

```python
d, C = 3073, 10
W_rand = np.random.randn(d, C)
import time
t1 = time.time()
l1, dW1 = svm_loss_naive(W_rand, X_train, y_train, reg)
t2 = time.time()
l2, dW2 = svm_loss_vectorized(W_rand, X_train, y_train, reg)
t3 = time.time()
print('Naive      -- run time:', t2 - t1, '(s)')
print('Vectorized -- run time:', t3 - t2, '(s)')
print('loss difference:', np.linalg.norm(l1 - l2))
print('gradient difference:', np.linalg.norm(dW1 - dW2))
```

*Kết quả:*

```text
Naive      -- run time: 7.34640693665 (s)
Vectorized -- run time: 0.365024089813 (s)
loss difference: 8.73114913702e-11
gradient difference: 1.87942037251e-10
```

Kết quả cho thấy cách tính *vectorization* nhanh hơn so với cách tính *naive* khoảng 20 lần. Hơn nữa, sự chênh lệch giữa kết quả của hai cách tính là rất nhỏ, đều nhỏ hơn `1e-10`; ta có thể sử dụng cách tính *vectorization* để cập nhật nghiệm sử dụng mini-batch gradient descent.

### 29.3.3 Mini-batch gradient descent cho multi-class SVM

Với các hàm đã viết, chúng ta có thể thực hiện việc huấn luyện multi-class SVM bằng đoạn code dưới đây.

```python
# Mini-batch gradient descent
def multiclass_svm_GD(X, y, Winit, reg, lr=.1, \
        batch_size = 1000, num_iters = 50, print_every = 10):
    W = Winit
    loss_history = []
    for it in xrange(num_iters):
        mix_ids = np.random.permutation(X.shape[0])
        n_batches = int(np.ceil(X.shape[0]/float(batch_size)))
        for ib in range(n_batches):
            ids = mix_ids[batch_size*ib: min(batch_size*(ib+1), X.shape[0])]
            X_batch = X[ids]
            y_batch = y[ids]
            lossib, dW = svm_loss_vectorized(W, X_batch, y_batch, reg)
            loss_history.append(lossib)
            W -= lr*dW
        if it % print_every == 0 and it > 0:
            print('it %d/%d, loss = %f' %(it, num_iters, loss_history[it]))
    return W, loss_history

d, C = X_train.shape[1], 10
reg = .1
W = 0.00001*np.random.randn(d, C)

W, loss_history = multiclass_svm_GD(X_train, y_train, W, reg, lr = 1e-8, num_iters = 50, print_every = 5)
```

*Kết quả:*

```text
epoch 5/50, loss = 5.482782
epoch 10/50, loss = 5.204365
epoch 15/50, loss = 4.885159
epoch 20/50, loss = 5.051539
epoch 25/50, loss = 5.060423
epoch 30/50, loss = 4.691241
epoch 35/50, loss = 4.841132
epoch 40/50, loss = 4.643097
epoch 45/50, loss = 4.691177
```

Ta thấy rằng giá trị *loss* có xu hướng giảm và hội tụ. Giá trị này sau mỗi vòng lặp được minh hoạ trong <FigRef figs="29.6">Hình 29.6</FigRef>.

<figure id="fig-29-6">
  <img src="/figures/ch29/fig-29-6.jpg" alt="Hình 29.6 Lịch sử loss qua các vòng lặp">
  <figcaption><strong>Hình 29.6:</strong> <em>Lịch sử loss</em> qua các vòng lặp. Ta thấy rằng <em>loss</em> có xu hướng giảm và hội tụ khá nhanh.</figcaption>
</figure>

Sau khi đã tìm được ma trận hệ số $\mathbf{W}$ đại diện cho mô hình multi-class SVM, chúng ta cần viết các hàm xác định nhãn của các điểm dữ liệu mới và đánh giá độ chính xác của mô hình như dưới đây:

```python
def multisvm_predict(W, X):
    Z = X.dot(W)
    return np.argmax(Z, axis=1)

def evaluate(W, X, y):
    y_pred = multisvm_predict(W, X)
    acc = 100*np.mean(y_pred == y)
    return acc
```

Việc tiếp theo là sử dụng tập validation để chọn ra các bộ tham số mô hình phù hợp. Có hai tham số trong thuật toán tối ưu multi-class SVM: *regularization* và *learning rate*. Hai tham số này sẽ được tìm dựa trên các cặp giá trị cho trước. Bộ giá trị khiến cho độ chính xác của mô hình trên tập validation cao nhất sẽ được dùng để đánh giá tập kiểm thử.

```python
lrs = [1e-9, 1e-8, 1e-7, 1e-6]
regs = [0.1, 0.01, 0.001, 0.0001]
best_W = 0
best_acc = 0
for lr in lrs:
    for reg in regs:
        W, loss_history = multiclass_svm_GD(X_train, y_train, W, reg, \
                            lr = 1e-8, num_iters = 100, print_every = 1e20)
        acc = evaluate(W, X_val, y_val)
        print('lr = %e, reg = %e, loss = %f, validation acc = %.2f' %(lr, reg, loss_history[-1], acc))
        if acc > best_acc:
            best_acc = acc
            best_W = W
```

*Kết quả:*

```text
lr = 1.000000e-09, reg = 1.000000e-01, loss = 4.422479, validation acc = 40.30
lr = 1.000000e-09, reg = 1.000000e-02, loss = 4.474095, validation acc = 40.70
lr = 1.000000e-09, reg = 1.000000e-03, loss = 4.240144, validation acc = 40.90
lr = 1.000000e-09, reg = 1.000000e-04, loss = 4.257436, validation acc = 41.40
lr = 1.000000e-08, reg = 1.000000e-01, loss = 4.482856, validation acc = 41.50
lr = 1.000000e-08, reg = 1.000000e-02, loss = 4.036566, validation acc = 41.40
lr = 1.000000e-08, reg = 1.000000e-03, loss = 4.085053, validation acc = 41.00
lr = 1.000000e-08, reg = 1.000000e-04, loss = 3.891934, validation acc = 41.40
lr = 1.000000e-07, reg = 1.000000e-01, loss = 3.947408, validation acc = 41.50
lr = 1.000000e-07, reg = 1.000000e-02, loss = 4.088984, validation acc = 41.90
lr = 1.000000e-07, reg = 1.000000e-03, loss = 4.073365, validation acc = 41.70
lr = 1.000000e-07, reg = 1.000000e-04, loss = 4.006863, validation acc = 41.80
lr = 1.000000e-06, reg = 1.000000e-01, loss = 3.851727, validation acc = 41.90
lr = 1.000000e-06, reg = 1.000000e-02, loss = 3.941015, validation acc = 41.80
lr = 1.000000e-06, reg = 1.000000e-03, loss = 3.995598, validation acc = 41.60
lr = 1.000000e-06, reg = 1.000000e-04, loss = 3.857822, validation acc = 41.80
```

Như vậy, độ chính xác cao nhất cho tập validation là 41.9%. Ma trận hệ số $\mathbf{W}$ tốt nhất đã được lưu trong biến `best_W`. Áp dụng mô hình này lên tập kiểm thử:

```python
acc = evaluate(best_W, X_test, y_test)
print('Accuracy on test data = %2f %%'%acc)
```

*Kết quả:*

```text
Accuracy on test data =  39.88 %
```

Như vậy, kết quả đạt được rơi vào khoảng gần 40 %. Bạn đọc có thể thử với các bộ tham số khác và có thể đạt được kết quả tốt hơn một vài phần trăm.

### 29.3.4 Minh họa nghiệm tìm được

Để ý rằng mỗi $\mathbf{w}_i$ có chiều giống như chiều của dữ liệu. Bằng cách bỏ ra các hệ số tương ứng với bias và *sắp xếp* lại các điểm của mỗi trong 10 vector hệ số tìm được, chúng ta sẽ thu được các *bức ảnh* cũng có kích thước $3 \times 32 \times 32$ như mỗi ảnh nhỏ trong cơ sở dữ liệu. <FigRef figs="29.7">Hình 29.7</FigRef> mô tả hệ số tìm được của mỗi $\mathbf{w}_i$.

<figure id="fig-29-7">
  <img src="/figures/ch29/fig-29-7.jpg" alt="Hình 29.7 Minh họa hệ số tìm được dưới dạng các bức ảnh">
  <figcaption><strong>Hình 29.7:</strong> Minh họa hệ số tìm được dưới dạng các bức ảnh.</figcaption>
</figure>

Ta thấy rằng hệ số tương ứng với mỗi lớp mô tả hình dạng khá giống với các bức ảnh trong lớp tương ứng, ví dụ như *car* và *truck* trông khá giống với các bức ảnh trong lớp *car* và *truck*. Hệ số của *ship* và *plane* có mang màu xanh của nước biển và bầu trời. Trong khi *horse* trông giống như một con ngựa hai đầu; điều này dễ hiểu vì trong tập training, các con ngựa có thể quay đầu về hai phía. Có thể nói theo một cách khác rằng các hệ số tìm được được coi như là các *ảnh đại diện* cho mỗi lớp. Vì sao chúng ta có thể nói như vậy?

Cùng xem lại cách xác định class cho một dữ liệu mới được thực hiện bằng cách tìm vị trí của giá trị lớn nhất trong *score vector* $\mathbf{W}^T\mathbf{x}$, tức

$$\text{class}(\mathbf{x}) = \arg\max_{i=1, 2, \dots, C} \mathbf{w}_i^T\mathbf{x}$$

Để ý rằng tích vô hướng chính là đại lượng đo sự tương quan giữa hai vector. Đại lượng này càng lớn thì sự tương quan càng cao, tức hai vector càng giống nhau. Như vậy, việc đi tìm nhãn của một bức ảnh mới chính là việc đi tìm bức ảnh đó gần với bức ảnh *đại diện* cho lớp nào nhất. Việc này khá giống với K-nearest neighbors, nhưng thay vì thực hiện KNN trên toàn bộ training data, chúng ta chỉ thực hiện trên 10 *bức ảnh* đại diện tìm được bằng multi-class SVM. Lập luận này cũng được áp dụng với softmax regression.

## 29.4 Thảo luận {#thao-luan}

- Giống như softmax regression, multi-class SVM vẫn được coi là một bộ phân lớp tuyến tính vì đường ranh giới giữa các lớp là các đường tuyến tính.
- Kernel SVM cũng hoạt động khá tốt, nhưng việc tính toán ma trận kernel có thể tốn nhiều thời gian và bộ nhớ. Hơn nữa, việc mở rộng nó ra cho bài toán multi-class classification thường không hiệu quả bằng multi-class SVM vì kỹ thuật được sử dụng vẫn là one-vs-rest. Một ưu điểm nữa của multi-class SVM là nó có thể được tối ưu bằng các phương pháp gradient descent, phù hợp với các bài toán với dữ liệu lớn. Việc đường ranh giới giữa các lớp là tuyến tính có thể được giải quyết bằng cách kết hợp nó với các deep neural network.
- Có một cách nữa mở rộng *hinge loss* cho bài toán multi-class classification là dùng *loss*: $\max(0, 1 - \mathbf{w}_{y_n}^T\mathbf{x}_n + \max_{j \ne y_n} \mathbf{w}_j^T\mathbf{x}_n)$. Đây chính là *vi phạm lớn nhất*, so với *tổng vi phạm* mà chúng ta sử dụng trong bài này.
- Trên thực tế, multi-class SVM và softmax regression có hiệu quả tương đương nhau (xem <https://goo.gl/xLccj3>). Có thể trong một bài toán cụ thể, phương pháp này tốt hơn phương pháp kia, nhưng điều ngược lại xảy ra trong các bài toán khác. Khi thực hành, nếu có thể, ta có thể thử cả hai phương pháp rồi chọn phương pháp cho kết quả tốt hơn.
