---
title: "Chương 9: K-nearest neighbors"
description: "Chương 9: K-nearest neighbors — lazy learning, tính khoảng cách hiệu quả, ví dụ trên cơ sở dữ liệu Iris, KNN cho regression, ưu và nhược điểm."
---

# Chương 9: K-nearest neighbors

## 9.1 Giới thiệu {#gioi-thieu}

Nếu như con người có kiểu học "nước đến chân mới nhảy" thì machine learning cũng có một thuật toán như vậy.

K-nearest neighbor (KNN) là một trong những thuật toán supervised learning đơn giản.

Khi huấn luyện, thuật toán này *không học* một điều gì từ dữ liệu huấn luyện mà *nhớ lại* một cách *máy móc* toàn bộ dữ liệu đó.

Đây cũng là *lý do* thuật toán này được *xếp vào loại* *lazy learning*, mọi *tính toán* được *thực hiện* khi nó cần *dự đoán* đầu ra của dữ liệu mới.

KNN có thể *áp dụng* được vào cả classification và regression.

KNN còn được gọi là một thuật toán *instance-based* [AKA91] hay *memory-based learning*.

Với KNN, trong bài toán classification, *nhãn* của một điểm dữ liệu *mới* được *suy ra* *trực tiếp* từ $K$ điểm dữ liệu *gần nhất* trong tập huấn luyện.

Nhãn đó có thể được *quyết định* bằng *bầu chọn theo đa số* (*majority voting*) trong số $K$ điểm gần nhất, hoặc nó có thể được *suy ra* bằng cách *đánh trọng số* khác nhau cho mỗi trong các điểm gần nhất đó rồi *suy ra* *kết quả*.

*Chi tiết* sẽ được *nêu* trong *phần tiếp theo*.

Trong bài toán regression, đầu ra của một điểm dữ liệu sẽ *bằng chính* đầu ra của điểm dữ liệu *đã biết* *gần nhất* (trong trường hợp $K = 1$), hoặc là *trung bình có trọng số* của đầu ra của những điểm gần nhất, hoặc bằng một *mối quan hệ* *dựa trên* các điểm gần nhất đó và *khoảng cách* tới chúng.

Một cách *ngắn gọn*, KNN là thuật toán *đi tìm* đầu ra của một điểm dữ liệu mới bằng cách *chỉ* *dựa trên* *thông tin* của $K$ điểm dữ liệu gần nhất trong tập huấn luyện.

<FigRef figs="9.1">Hình 9.1</FigRef> *mô tả* một bài toán *phân lớp* với ba class: *đỏ, lam, lục*.

Các *hình tròn* nhỏ với *màu khác nhau* *thể hiện* dữ liệu huấn luyện của các class khác nhau.

Các *vùng màu nền* khác nhau *thể hiện* *lãnh thổ* của mỗi class.

Tại một điểm *bất kỳ*, class của nó được *xác định* *dựa trên* class của điểm *gần nó nhất* trong tập huấn luyện.

<figure id="fig-9-1">
  <img src="/figures/ch09/fig-9-1.jpg" alt="Hình 9.1 Ví dụ về 1NN">
  <figcaption><strong>Hình 9.1:</strong> Ví dụ về 1NN. Các hình tròn là các điểm dữ liệu huấn luyện. Các hình khác màu thể hiện các lớp khác nhau. Các vùng nền thể hiện các điểm được phân loại vào lớp có màu tương ứng khi sử dụng 1NN (Nguồn: K-nearest neighbors algorithm – Wikipedia).</figcaption>
</figure>

Trong hình này, có một vài vùng *nhỏ* *xen lẫn* vào các vùng *lớn hơn* *khác màu*.

Ví dụ có một điểm *màu lục* ở *gần* *góc 11 giờ* *nằm giữa* hai vùng lớn với nhiều dữ liệu màu đỏ và lam.

Điểm này *rất có thể* là *nhiễu*.

Việc này *nhiều khả năng* sẽ *dẫn đến* việc *phân lớp sai* cho một điểm dữ liệu *kiểm thử* *rơi vào* *khu vực* này.

KNN là một *ví dụ* *rõ nhất* của overfitting.

Với mô hình này, *mọi* điểm trong tập huấn luyện đều được mô hình *mô tả* một cách *chính xác*, vì vậy, nó rất *nhạy cảm* với *nhiễu*.

Mặc dù có nhiều *hạn chế*, KNN vẫn là một *giải pháp đầu tiên* nên *nghĩ tới* khi *giải quyết* một bài toán machine learning.

Khi làm các bài toán machine learning nói chung, *không có mô hình đúng hay sai, chỉ có mô hình cho kết quả tốt hơn*.

*Chúng ta luôn cần một mô hình đơn giản để giải quyết bài toán, sau đó dần dần tìm cách tăng chất lượng của mô hình.*

## 9.2 Tính khoảng cách hiệu quả {#tinh-khoang-cach-hieu-qua}

KNN là một thuật toán *lazy learning*, không có *hàm mất mát* nào và bài toán *tối ưu* nào phải *thực hiện* trong quá trình huấn luyện.

*Mọi* *tính toán* được *thực hiện* ở bước *kiểm thử*.

*Vì* KNN *ra quyết định* *dựa trên* các điểm *gần nhất* nên có hai *vấn đề* ta cần *lưu tâm*.

*Thứ nhất*, *khoảng cách* được *định nghĩa* như thế nào.

*Thứ hai*, cần phải *tính toán* *khoảng cách* như thế nào cho *hiệu quả*.

Với vấn đề *thứ nhất*, mỗi điểm dữ liệu được *thể hiện* bằng một vector đặc trưng, khoảng cách giữa hai điểm *chính là* khoảng cách giữa hai vector đó.

*Để đo* khoảng cách trong *không gian nhiều chiều*, *norm* (xem Mục 1.14) thường được *sử dụng*, và *norm* *phổ biến nhất* là $\ell_2$ *norm*, *chính là* khoảng cách Euclid *quen thuộc*.

Ta cần *lưu ý* tới vấn đề thứ hai *hơn*, *đặc biệt* với các bài toán với tập huấn luyện *lớn* và vector đặc trưng có *kích thước* *lớn* (*large-scale problem*).

*Giả sử* các vector đặc trưng huấn luyện là các *cột* của ma trận $\mathbf{X} \in \mathbb{R}^{d \times N}$ với $d$ và $N$ *lớn*, KNN sẽ phải *tính toán* khoảng cách từ một điểm dữ liệu *mới* $\mathbf{z} \in \mathbb{R}^d$ đến *toàn bộ* $N$ điểm dữ liệu *đã cho* và *chọn ra* $K$ khoảng cách *nhỏ nhất*.

*Nếu* không có một *cách tính* *hiệu quả*, *khối lượng tính toán* ở đây sẽ *rất lớn*.

*Đây* cũng là *cái giá* *phải trả* cho việc *lazy learning*.

*Tiếp theo*, chúng ta *cùng* *thực hiện* một vài *phân tích* *toán học* để *tìm ra* cách tính các khoảng cách một cách *hiệu quả*.

**Khoảng cách từ một điểm tới từng điểm trong một tập hợp**

Khoảng cách Euclid từ một điểm $\mathbf{z}$ tới một điểm $\mathbf{x}_i$ trong tập huấn luyện *được định nghĩa bởi* $\|\mathbf{z} - \mathbf{x}_i\|_2$.

*Vì* trong *cách tính* này có một *bước* phải *tính* *căn bậc hai* nên *người ta* *thường* tính $\|\mathbf{z} - \mathbf{x}_i\|_2^2$.

*Nếu* *việc* tính khoảng cách *chỉ* để *phục vụ* việc *sắp xếp* thì ta *không cần* tính căn bậc hai *sau* bước này *nữa*.

*Để ý* *rằng*

$$\|\mathbf{z} - \mathbf{x}_i\|_2^2 = (\mathbf{z} - \mathbf{x}_i)^T(\mathbf{z} - \mathbf{x}_i) = \|\mathbf{z}\|_2^2 + \|\mathbf{x}_i\|_2^2 - 2\mathbf{x}_i^T\mathbf{z} \tag{9.1}$$

*Từ đây*, *nếu* *nhiệm vụ* *chỉ* là *tìm ra* $\mathbf{x}_i$ *gần* với $\mathbf{z}$ *nhất*, *số hạng* *đầu tiên* có thể được *bỏ qua*.

*Hơn nữa*, *nếu* có *nhiều* điểm dữ liệu trong tập *kiểm thử*, các *giá trị* $\|\mathbf{x}_i\|_2^2$ có thể *được* *tính* và *lưu trước* vào *bộ nhớ*.

*Khi đó*, ta *chỉ cần* *tính* các *tích vô hướng* $\mathbf{x}_i^T\mathbf{z}$.

*Để thấy* *rõ hơn*, chúng ta *cùng* *làm* một *ví dụ* trên Python.

*Trước hết*, *chọn* $d$ và $N$ là các giá trị *lớn* và *khai báo* *ngẫu nhiên* $\mathbf{X}$ và $\mathbf{z}$.

*Lưu ý* *rằng* *vì* dữ liệu trong Python *thường* *được* *lưu* ở *dạng hàng*, *khi* *lập trình* ta *cần* *thay đổi* *một chút*.

```python
from __future__ import print_function
import numpy as np
from time import time # for comparing runing time
d, N = 1000, 10000 # dimension, number of training points
X = np.random.randn(N, d) # N d-dimensional points
z = np.random.randn(d)
```

*Tiếp theo*, ta *viết* *ba* *hàm số*:

1. `dist_pp(z, x)` *tính* *bình phương* khoảng cách Euclid *giữa* hai vector $\mathbf{z}$ và $\mathbf{x}$. Hàm này *thực hiện* cách tính *trực tiếp*, tức *tính* *hiệu* rồi *lấy* *bình phương* $\ell_2$ *norm* của vector *hiệu*.
2. `dist_ps_naive(z, X)` *tính* *bình phương* khoảng cách *giữa* $\mathbf{z}$ và *mỗi* *hàng* của $\mathbf{X}$. *Trong* hàm này, các *khoảng cách* *được* *tính* *dựa trên* việc tính *từng cặp* `dist_pp(z, X[i])`.
3. `dist_ps_fast(z, X)` *tính* *bình phương* khoảng cách *giữa* $\mathbf{z}$ và *mỗi* *hàng* của $\mathbf{X}$, *tuy nhiên*, *kết quả* *được* *tính* *dựa trên* *đẳng thức* (9.1). *Khi* có *nhiều* điểm dữ liệu *được* *lưu* trong $\mathbf{X}$, ta *cần* *tính* *tổng bình phương* các *phần tử* của *mỗi* điểm dữ liệu và *tính* tích $\mathbf{X}^T\mathbf{z}$.

*Đoạn code* dưới đây *thể hiện* cách tính khoảng cách từ một điểm $\mathbf{z}$ tới một tập hợp điểm $\mathbf{X}$ bằng hai cách.

*Kết quả* và *thời gian chạy* của *mỗi* hàm cũng *được* *in ra* để *so sánh*.

```python
# naively compute square distance between two vector
def dist_pp(z, x):
    d = z - x.reshape(z.shape) # force x and z to have the same dims
    return np.sum(d*d)

# from one point to each point in a set, naive
def dist_ps_naive(z, X):
    N = X.shape[0]
    res = np.zeros((1, N))
    for i in range(N):
        res[0][i] = dist_pp(z, X[i])
    return res

# from one point to each point in a set, fast
def dist_ps_fast(z, X):
    X2 = np.sum(X*X, 1) # square of l2 norm of each ROW of X
    z2 = np.sum(z*z) # square of l2 norm of z
    return X2 + z2 - 2*X.dot(z) # z2 can be ignored

t1 = time()
D1 = dist_ps_naive(z, X)
print('naive point2set, running time:', time() - t1, 's')

t1 = time()
D2 = dist_ps_fast(z, X)
print('fast point2set , running time:', time() - t1, 's')
print('Result difference:', np.linalg.norm(D1 - D2))
```

Kết quả:

```text
naive point2set, running time: 0.0932548046112 s
fast point2set , running time: 0.0514178276062 s
Result difference: 2.1148196553e-11
```

*Kết quả* *chỉ ra* rằng hàm `dist_ps_fast(z, X)` *chạy* *nhanh hơn* *gần* *gấp đôi* so với hàm `dist_ps_naive(z, X)` (số này còn *lớn hơn* nữa khi kích thước dữ liệu *tăng lên*).

*Quan trọng hơn*, sự *chênh lệch* của kết quả hai phép tính là một số *rất nhỏ*.

*Điều này* *chỉ ra* rằng `dist_ps_fast(z, X)` *nên* *được* *ưu tiên* hơn.

**Khoảng cách giữa từng cặp điểm trong hai tập hợp**

*Thông thường, ta không những phải tính khoảng cách từ một điểm* $\mathbf{z}$ *tới tập hợp các điểm* $\mathbf{X}$, *mà thường xuyên còn phải tính khoảng cách giữa nhiều điểm* $\mathbf{Z}$ *tới* $\mathbf{X}$.

*Nói đúng hơn*, ta phải tính từng cặp khoảng cách giữa mỗi điểm trong tập kiểm thử và một điểm trong tập huấn luyện.

*Nếu* *mỗi* tập có 1000 phần tử, ta *sẽ* phải tính *một triệu* khoảng cách–*là* một số *rất lớn*.

*Nếu* không có một *phương pháp tính* *hiệu quả*, *thời gian thực hiện* sẽ là *rất lớn*.

*Dưới đây* là *đoạn code* *thực hiện* cách tính bình phương khoảng cách giữa các cặp điểm trong hai tập điểm *sử dụng* hai phương pháp *khác nhau*.

*Phương pháp* *thứ nhất* *sử dụng* một vòng `for` *tính* khoảng cách từ *từng* điểm trong tập *thứ nhất* *đến* *tất cả* các điểm trong tập *thứ hai* *sử dụng* hàm `dist_ps_fast(z, X)` *ở trên*.

*Phương pháp* *thứ hai* *tiếp tục* *sử dụng* (9.1) cho *trường hợp tổng quát*.

```python
M = 100
Z = np.random.randn(M, d)

# from each point in one set to each point in another set, half fast
def dist_ss_0(Z, X):
    M = Z.shape[0]
    N = X.shape[0]
    res = np.zeros((M, N))
    for i in range(M):
        res[i] = dist_ps_fast(Z[i], X)
    return res

# from each point in one set to each point in another set, fast
def dist_ss_fast(Z, X):
    X2 = np.sum(X*X, 1) # square of l2 norm of each ROW of X
    Z2 = np.sum(Z*Z, 1) # square of l2 norm of each ROW of Z
    return Z2.reshape(-1, 1) + X2.reshape(1, -1) - 2*Z.dot(X.T)

t1 = time()
D3 = dist_ss_0(Z, X)
print('half fast set2set running time:', time() - t1, 's')
t1 = time()
D4 = dist_ss_fast(Z, X)
print('fast set2set running time', time() - t1, 's')
print('Result difference:', np.linalg.norm(D3 - D4))
```

Kết quả:

```text
half fast set2set running time: 4.33642292023 s
fast set2set running time 0.0583250522614 s
Result difference: 9.93586539607e-11
```

*Điều này* *chỉ ra* rằng hai *cách tính* cho *kết quả* *chênh lệch* nhau *không đáng kể*.

*Trong khi* đó `dist_ss_fast(Z, X)` *chạy* *nhanh hơn* `dist_ss_0(Z, X)` *nhiều lần*.

*Khi* *làm việc* trên python, chúng ta có *thể* *sử dụng* hàm `cdist` (<https://goo.gl/vYMnmM>) trong `scipy.spatial.distance`, *hoặc* hàm `pairwise_distances` (<https://goo.gl/QK6Zyi>) trong `sklearn.metrics.pairwise`.

*Các* hàm này *giúp* tính khoảng cách *từng cặp* điểm trong hai tập hợp *khá* *hiệu quả*.

*Phần* *còn lại* của chương này sẽ *trực tiếp* *sử dụng* thư viện scikit-learn cho KNN.

*Việc* *viết lại* thuật toán này *không quá* *phức tạp* khi *đã có* một hàm *tính* khoảng cách *hiệu quả*.

*Nếu* *thực hiện* trên GPU, bạn đọc có *thể* *tham khảo* *thêm* *bài báo* [JDJ17] và *source code* của nó *tại* <https://github.com/facebookresearch/faiss>.

## 9.3 Ví dụ trên cơ sở dữ liệu Iris {#vi-du-iris}

### 9.3.1 Bộ cơ sở dữ liệu hoa Iris (Iris flower dataset).

Iris flower dataset (<https://goo.gl/eUy83R>) *là* một bộ dữ liệu *nhỏ*.

*Bộ* dữ liệu này *bao gồm* *thông tin* của *ba* class hoa Iris (một *loài* hoa lan) *khác nhau*: Iris setosa, Iris virginica và Iris versicolor.

*Mỗi* class có 50 *bông hoa* với dữ liệu là *bốn* *thông tin*: *chiều dài*, *chiều rộng* *đài hoa* (*sepal*), và *chiều dài*, *chiều rộng* *cánh hoa* (*petal*).

<FigRef figs="9.2">Hình 9.2</FigRef> *là* *ví dụ* về hình ảnh của *ba* loại hoa.

<figure id="fig-9-2">
  <img src="/figures/ch09/fig-9-2.jpg" alt="Hình 9.2 Ba loại hoa lan trong bộ cơ sở dữ liệu hoa Iris">
  <figcaption><strong>Hình 9.2:</strong> Ba loại hoa lan trong bộ cơ sở dữ liệu hoa Iris.</figcaption>
</figure>

*Chú ý* *rằng* các điểm dữ liệu *không phải* là các *bức ảnh* mà *chỉ* là một vector đặc trưng *bốn chiều* gồm bốn thông tin *ở trên*.

### 9.3.2 Thí nghiệm

*Trong* phần này, chúng ta sẽ *tách* 150 điểm dữ liệu trong Iris flower dataset *ra thành* hai tập huấn luyện và *kiểm thử*.

KNN sẽ *dựa vào* *thông tin* trong tập huấn luyện để *dự đoán* xem *mỗi* dữ liệu trong tập *kiểm thử* *tương ứng* với loại hoa nào.

*Dữ liệu* được *dự đoán* này sẽ được *đối chiếu* với dữ liệu *thật* để *đánh giá* *hiệu quả* của KNN.

*Trước tiên*, chúng ta *cần* *khai báo* vài thư viện. Iris flower dataset *có sẵn* trong thư viện scikit-learn.

```python
from __future__ import print_function
import numpy as np
from sklearn import neighbors, datasets
from sklearn.model_selection import train_test_split # for splitting data
from sklearn.metrics import accuracy_score           # for evaluating results
```

*Tiếp theo*, ta sẽ *load* cơ sở dữ liệu này và *chọn ra* *ngẫu nhiên* 130 mẫu làm test set, 20 mẫu *còn lại* được *dùng* làm training set.

```python
np.random.seed(7)
iris = datasets.load_iris()
iris_X = iris.data
iris_y = iris.target
print('Labels:', np.unique(iris_y))

# split train and test
X_train, X_test, y_train, y_test = train_test_split(iris_X, iris_y, test_size=130)
print('Train size:', X_train.shape[0], ', test size:', X_test.shape[0])
```

```text
Labels: [0 1 2]
Train size: 20 , test size: 130
```

*Dòng* `np.random.seed(7)` để *đảm bảo* rằng *khi* các bạn *chạy lại* các đoạn code này *cũng* *nhận* được kết quả *tương tự*.

*Có thể* *thay* 7 bằng một số tự nhiên *bất kỳ* 32 bit.

**Kết quả với 1NN**

*Tới đây*, ta *trực tiếp* *sử dụng* thư viện scikit-learn cho KNN. *Xét* *ví dụ* *đầu tiên* với $K = 1$.

```python
model = neighbors.KNeighborsClassifier(n_neighbors = 1, p = 2)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy of 1NN: %.2f %%" %(100*accuracy_score(y_test, y_pred)))
```

Kết quả:

```text
Accuracy of 1NN: 92.31 %
```

Kết quả *thu được* *là* 92.31% (*tỉ lệ* các mẫu *được* *phân loại* *chính xác*). *Ở đây*, `n_neighbors = 1` *chỉ ra* rằng ta *chỉ* *lấy* một điểm *gần nhất*, tức $K = 1$, `p = 2` *chính là* $\ell_2$ *norm* ta *đã chọn* *để* *tính* khoảng cách.

*Bạn đọc* có *thể* *thử* với `p = 1` *tương ứng* với khoảng cách $\ell_1$ *norm*.

**Kết quả với 7NN**

*Như* đã *đề cập*, 1NN rất *dễ* *gây ra* *hiện tượng* overfitting.

*Để* *giảm thiểu* việc này, ta có *thể* *tăng* *lượng* điểm *lân cận* lên, *ví dụ* bảy điểm, và *xem xét* trong bảy điểm *gần nhất*, *đa số* chúng *thuộc vào* class nào.

```python
model = neighbors.KNeighborsClassifier(n_neighbors = 7, p = 2)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy of 7NN with major voting: %.2f %%" %(100*accuracy_score(y_test, y_pred)))
```

Kết quả:

```text
Accuracy of 7NN with major voting: 93.85 %
```

Ta *nhận thấy* rằng *độ chính xác* đã *tăng lên* khi ta *dự đoán* *dựa trên* nhiều *lân cận* hơn.

**Đánh trọng số cho các điểm lân cận**

*Trong* *kỹ thuật* *majority voting* *bên trên*, *mỗi* trong bảy điểm *gần nhất* *được* *coi* là có *vai trò* *như nhau* và *giá trị* *lá phiếu* của *mỗi* điểm này là *như nhau*.

*Như thế* có *thể* *không* *công bằng*, *vì* những điểm *gần hơn* *cần* có trọng số *cao hơn*.

*Vì vậy*, ta sẽ *đánh trọng số* *khác nhau* cho *mỗi* trong bảy điểm *gần nhất* này.

*Cách* *đánh trọng số* *phải* *thỏa mãn* *điều kiện* là một điểm *càng* *gần* điểm *kiểm thử* phải *được* đánh trọng số *càng cao*.

*Cách* *đơn giản nhất* là *lấy* *nghịch đảo* của khoảng cách này.

*Trong trường hợp test data trùng với một điểm dữ liệu trong training data, tức khoảng cách bằng 0, ta lấy luôn đầu ra của điểm training data.*

Scikit-learn *giúp* chúng ta *đơn giản hóa* việc này *bằng cách* *gán* *thuộc tính* `weights = 'distance'`.

(*Giá trị* *mặc định* của `weights` là `'uniform'`, *tương ứng* với việc *coi* *tất cả* các điểm *lân cận* có *giá trị* *như nhau* như *ở trên*).

```python
model = neighbors.KNeighborsClassifier(n_neighbors = 7, p = 2, weights = 'distance')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy of 7NN (1/distance weights): %.2f %%" %(100*accuracy_score(y_test, y_pred)))
```

Kết quả:

```text
Accuracy of 7NN (1/distance weights): 94.62 %
```

*Độ chính xác* *tiếp tục* được *tăng lên*.

**K-nearest neighbors với trọng số tự định nghĩa**

*Ngoài* 2 phương pháp đánh trọng số `weights = 'uniform'` và `weights = 'distance'` *ở trên*, scikit-learn còn *cung cấp* cho chúng ta *một cách* để đánh trọng số *một cách* *tùy chọn*.

*Ví dụ*, một cách đánh trọng số *phổ biến* khác thường *được* *dùng* là

$$w_i = \exp\left(\frac{-\|\mathbf{z} - \mathbf{x}_i\|_2^2}{\sigma^2}\right)$$

*trong đó* $w_i$ là *trọng số* của điểm *gần* thứ $i$ ($\mathbf{x}_i$) của điểm dữ liệu *đang xét* $\mathbf{z}$, $\sigma$ là *một số* *dương*.

*Hàm số* này cũng *thỏa mãn* *điều kiện* điểm *càng* *gần* $\mathbf{z}$ thì *trọng số* *càng* *cao* (*cao nhất* *bằng* 1).

*Với* hàm số này, chúng ta có *thể* *lập trình* như sau:

```python
def myweight(distances):
    sigma2 = .4 # we can change this number
    return np.exp(-distances**2/sigma2)

model = neighbors.KNeighborsClassifier(n_neighbors = 7, p = 2, weights = myweight)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy of 7NN (customized weights): %.2f %%" %(100*accuracy_score(y_test, y_pred)))
```

Kết quả:

```text
Accuracy of 7NN (customized weights): 95.38 %
```

*Kết quả* *tiếp tục* *tăng lên* *một chút*. *Với* *từng* bài toán, chúng ta có *thể* *thay* các *thuộc tính* của KNN *bằng* các giá trị *khác nhau* và *chọn ra* giá trị *tốt nhất* *thông qua* cross-validation.

## 9.4 Thảo luận {#thao-luan}

### 9.4.1 KNN cho Regression

*Với* bài toán regression, chúng ta *cũng* *hoàn toàn* có *thể* *sử dụng* phương pháp *tương tự*: *đầu ra* của một điểm *được* *xác định* *dựa trên* *đầu ra* của các điểm *lân cận* và khoảng cách *tới* chúng.

*Giả sử* $\mathbf{x}_1, \dots, \mathbf{x}_K$ là $K$ *điểm lân cận* của một điểm dữ liệu $\mathbf{z}$ với *đầu ra* *tương ứng* là $y_1, \dots, y_K$.

*Giả sử* các *trọng số* *ứng với* các *lân cận* này *tính được* là $w_1, \dots, w_K$.

*Kết quả* *dự đoán* *đầu ra* của $\mathbf{z}$ có *thể* *được* *xác định* *bởi*

$$\frac{w_1y_1 + w_2y_2 + \cdots + w_Ky_K}{w_1 + w_2 + \cdots + w_K} \tag{9.2}$$

<FigRef figs="9.3">Hình 9.3</FigRef> *là* một *ví dụ* về KNN cho regression với $K = 5$, *sử dụng* hai cách đánh trọng số *khác nhau*. *Ta* có *thể* *thấy* rằng `weights = 'distance'` có *xu hướng* *gây ra* overfitting.

<figure id="fig-9-3">
  <img src="/figures/ch09/fig-9-3.jpg" alt="Hình 9.3 KNN cho bài toán Regression">
  <figcaption><strong>Hình 9.3:</strong> KNN cho bài toán Regression (Nguồn: <em>Nearest neighbors regression–scikit-learn–</em><a href="https://goo.gl/9VyBF3">https://goo.gl/9VyBF3</a>).</figcaption>
</figure>

### 9.4.2 Ưu điểm của KNN

1. *Độ phức tạp* tính toán của *quá trình* huấn luyện là *bằng* 0.
2. *Việc* *dự đoán* kết quả của dữ liệu *mới* rất *đơn giản* (*sau khi* đã *xác định được* các điểm *lân cận*).
3. *Không cần* *giả sử* về *phân phối* của các class.

### 9.4.3 Nhược điểm của KNN

1. KNN rất *nhạy cảm* với *nhiễu* khi $K$ *nhỏ*.
2. *Như* đã *nói*, KNN là một *thuật toán* mà *mọi* tính toán đều *nằm* ở *khâu kiểm thử*. *Trong đó* việc tính khoảng cách tới *từng* điểm dữ liệu trong tập huấn luyện *tốn* *rất nhiều* *thời gian*, *đặc biệt* là với các *cơ sở dữ liệu* có *số chiều* lớn và có *nhiều* điểm dữ liệu. *Với* $K$ *càng* lớn thì *độ phức tạp* cũng sẽ *tăng lên*. *Ngoài ra*, việc *lưu* *toàn bộ* dữ liệu trong *bộ nhớ* cũng *ảnh hưởng* tới *hiệu năng* của KNN.

### 9.4.4 Đọc thêm

1. *Tutorial To Implement k-Nearest Neighbors in Python From Scratch* (<https://goo.gl/J78Qso>).
2. *Source code* cho chương này có *thể* *được* *tìm thấy* tại <https://goo.gl/asF58Q>.
