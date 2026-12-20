---
title: "Chương 10: K-means clustering"
description: "Chương 10: K-means clustering — hàm mất mát và thuật toán tối ưu, ví dụ trên Python, phân nhóm chữ số MNIST, tách vật thể trong ảnh, nén ảnh, hạn chế và ứng dụng."
---

# Chương 10: K-means clustering

## 10.1 Giới thiệu {#gioi-thieu}

Chúng ta đã làm quen với linear regression, một mô hình đơn giản trong supervised learning.

Trong chương này, một mô hình đơn giản khác trong unsupervised learning sẽ được trình bày.

Thuật toán này có tên là phân nhóm $K$-means ($K$-means clustering).

Trong $K$-means clustering, chúng ta không biết nhãn của từng điểm dữ liệu.

Mục đích là làm thế nào để phân dữ liệu thành các cụm (cluster) khác nhau sao cho dữ liệu trong cùng một cụm có những tính chất giống nhau.

**Ví dụ:** Một công ty muốn tạo ra một chính sách ưu đãi cho những nhóm khách hàng khác nhau dựa trên sự tương tác giữa mỗi khách hàng với công ty đó (số năm là khách hàng; số tiền khách hàng đã chi trả cho công ty; độ tuổi; giới tính; thành phố; nghề nghiệp; v.v.).

Giả sử công ty đó có rất nhiều dữ liệu của rất nhiều khách hàng nhưng chưa làm công việc phân nhóm khách hàng.

$K$-means clustering là một thuật toán có thể giúp thực hiện công việc này.

Sau khi đã phân ra được từng nhóm, nhân viên công ty đó có thể lựa chọn ra một vài khách hàng trong mỗi nhóm để quyết định xem mỗi nhóm tương ứng với nhóm khách hàng nào.

Phần việc cuối cùng này cần sự can thiệp của con người, nhưng lượng công việc đã được rút gọn đi rất nhiều.

Một định nghĩa đơn giản của nhóm/cụm (cluster) là tập hợp các điểm có các vector đặc trưng *gần nhau*.

Việc đo khoảng cách giữa các vector thường được thực hiện dựa trên norm, trong đó khoảng cách Euclid, tức $\ell_2$ norm, được sử dụng phổ biến hơn cả.

<FigRef figs="10.1">Hình 10.1</FigRef> là một ví dụ về dữ liệu được phân vào ba cluster[^1].

Giả sử mỗi cluster có một điểm đại diện (centroid) màu vàng, và nhóm của mỗi điểm được xác định qua việc nó gần với centroid nào nhất trong ba centroid.

Tới đây, chúng ta có một bài toán thú vị: *Trên một vùng biển hình vuông lớn có ba đảo hình vuông, tam giác, và tròn màu vàng như trên* <FigRef figs="10.1">Hình 10.1</FigRef>.

*Một điểm trên biển được gọi là thuộc lãnh hải của một đảo nếu nó nằm gần đảo này hơn so với hai đảo kia.*

*Hãy xác định ranh giới lãnh hải giữa các đảo.*

<figure id="fig-10-1">
  <img src="/figures/ch10/fig-10-1.jpg" alt="Hình 10.1 Ví dụ với ba cụm dữ liệu">
  <figcaption><strong>Hình 10.1:</strong> Ví dụ với ba cụm dữ liệu trong không gian hai chiều.</figcaption>
</figure>

Cũng trên <FigRef figs="10.1">Hình 10.1</FigRef>, các vùng với màu nền khác nhau biểu diễn lãnh hải của mỗi đảo.

Chúng ta thấy rằng đường phân định giữa các lãnh hải là các đường thẳng.

Chính xác hơn, chúng là các đường trung trực của các cặp đảo gần nhau.

Vì vậy, lãnh hải của một đảo sẽ là một hình đa giác.

Cách phân chia dựa trên khoảng cách tới điểm gần nhất này trong toán học được gọi là Voronoi diagram[^2].

Trong không gian ba chiều, lấy ví dụ là các hành tinh, *lãnh không* của mỗi hành tinh sẽ là một đa diện.

Trong không gian nhiều chiều hơn, chúng ta sẽ có những *siêu đa diện* (*hyperpolygon*).

Quay lại với bài toán phân nhóm và cụ thể là thuật toán $K$-means clustering, chúng ta cùng thảo luận cơ sở toán học, cách xây dựng và tối ưu hàm mất mát của nó.

## 10.2 Phân tích toán học {#phan-tich-toan-hoc}

Mục đích cuối cùng của thuật toán $K$-means clustering là từ dữ liệu đầu vào và số lượng nhóm cần tìm, hãy xác định centroid của mỗi nhóm và phân các điểm dữ liệu vào các nhóm tương ứng.

Giả sử thêm rằng mỗi điểm dữ liệu chỉ thuộc vào đúng một nhóm.

Giả sử $N$ điểm dữ liệu trong training set được ghép lại thành $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_N] \in \mathbb{R}^{d \times N}$ và $K < N$ là số cluster được xác định trước.

Ta cần tìm các centroid $\mathbf{m}_1, \mathbf{m}_2, \dots, \mathbf{m}_K \in \mathbb{R}^{d \times 1}$ và label của mỗi điểm dữ liệu.

Ở đây, mỗi cluster được đại diện bởi một label, thường là một số tự nhiên từ 1 đến $K$.

Nhắc lại rằng các điểm dữ liệu trong bài toán $K$-means clustering ban đầu không có label cụ thể, nhiệm vụ của ta là đi tìm label của chúng sao cho các điểm có cùng label nằm gần nhau, tạo thành một cluster.

Với mỗi điểm dữ liệu $\mathbf{x}_i$, ta cần tìm label $y_i = k$ của nó, ở đây $k \in \{1, 2, \dots, K\}$.

Một kỹ thuật khác thường được dùng để biểu diễn label này có tên là *one-hot coding*.

Mỗi label $k$ được thay thế bằng một *vector hàng* $\mathbf{y}_i \in \mathbb{R}^{1 \times K}$–được gọi là *label vector*, trong đó tất cả các phần tử của $\mathbf{y}_i$ bằng 0, ngoại trừ phần tử ở vị trí thứ $k$ bằng 1.

Cụ thể, $y_{ij} = 0, \forall j \neq k, y_{ik} = 1$.

Khi *chồng* các vector $\mathbf{y}_i$ lên nhau, ta được một ma trận label $\mathbf{Y} \in \mathbb{R}^{N \times K}$.

Nhắc lại rằng $y_{ij}$ là phần tử hàng thứ $i$, cột thứ $j$ của ma trận $\mathbf{Y}$, và nó cũng chính là phần tử thứ $j$ của vector $\mathbf{y}_i$.

Ví dụ, nếu một điểm dữ liệu có label vector là $[1, 0, 0, \dots, 0]$ thì nó thuộc vào cluster thứ nhất, là $[0, 1, 0, \dots, 0]$ thì nó thuộc vào cluster thứ hai, v.v.

Ràng buộc của $\mathbf{y}_i$ có thể viết dưới dạng toán học như sau:

$$y_{ij} \in \{0, 1\}, \forall i, j; \sum_{j=1}^K y_{ij} = 1, \forall i \tag{10.1}$$

### 10.2.1 Hàm mất mát và bài toán tối ưu

Nếu gọi $\mathbf{m}_k \in \mathbb{R}^d$ là centroid của mỗi cluster và thay thế tất cả các điểm được phân vào cluster này bởi $\mathbf{m}_k$, một điểm dữ liệu $\mathbf{x}_i$ được phân vào cluster $k$ sẽ bị sai số là $(\mathbf{x}_i - \mathbf{m}_k)$.

Chúng ta mong muốn vector sai số này gần với vector không, tức $\mathbf{x}_i$ gần với $\mathbf{m}_k$.

Một đại lượng đơn giản giúp đo khoảng cách giữa hai điểm là (bình phương) khoảng cách Euclid $\|\mathbf{x}_i - \mathbf{m}_k\|_2^2$.

Hơn nữa, vì $\mathbf{x}_i$ được phân vào cluster $k$ nên $y_{ik} = 1, y_{ij} = 0, \forall j \neq k$.

Khi đó, biểu thức khoảng cách Euclid có thể được viết lại thành

$$\|\mathbf{x}_i - \mathbf{m}_k\|_2^2 = y_{ik}\|\mathbf{x}_i - \mathbf{m}_k\|_2^2 = \sum_{j=1}^K y_{ij}\|\mathbf{x}_i - \mathbf{m}_j\|_2^2 \tag{10.2}$$

Như vậy, sai số trung bình cho toàn bộ dữ liệu sẽ là:

$$\mathcal{L}(\mathbf{Y}, \mathbf{M}) = \frac{1}{N}\sum_{i=1}^N \sum_{j=1}^K y_{ij}\|\mathbf{x}_i - \mathbf{m}_j\|_2^2 \tag{10.3}$$

Trong đó $\mathbf{M} = [\mathbf{m}_1, \mathbf{m}_2, \dots, \mathbf{m}_K] \in \mathbb{R}^{d \times K}$ là ma trận tạo bởi $K$ centroid.

Hàm mất mát trong bài toán $K$-means clustering là $\mathcal{L}(\mathbf{Y}, \mathbf{M})$ với ràng buộc như được nêu trong (10.1).

Tóm lại, bài toán cần tối ưu là

$$\mathbf{Y}, \mathbf{M} = \argmin_{\mathbf{Y}, \mathbf{M}} \frac{1}{N}\sum_{i=1}^N \sum_{j=1}^K y_{ij}\|\mathbf{x}_i - \mathbf{m}_j\|_2^2 \tag{10.4}$$

thỏa mãn:

$$y_{ij} \in \{0, 1\}, \forall i, j; \sum_{j=1}^K y_{ij} = 1, \forall i$$

### 10.2.2 Thuật toán tối ưu hàm mất mát

Bài toán (10.4) là một bài toán khó tìm *điểm tối ưu* vì nó có thêm các điều kiện ràng buộc.

*Bài toán này thuộc loại mix-integer programming (điều kiện biến là số nguyên) - là loại rất khó tìm nghiệm tối ưu toàn cục.*

Tuy nhiên, trong một số trường hợp chúng ta vẫn có thể tìm được phương pháp để tìm được nghiệm gần đúng.

Một kỹ thuật đơn giản và phổ biến để giải bài toán (10.4) là xen kẽ giải $\mathbf{Y}$ và $\mathbf{M}$ khi biến còn lại được cố định tới khi hàm mất mát hội tụ.

Chúng ta sẽ lần lượt giải quyết hai bài toán sau.

**Cố định M, tìm Y**

**Giả sử đã tìm được các centroid, hãy tìm các label vector để hàm mất mát đạt giá trị nhỏ nhất.** Điều này tương đương với việc tìm cluster cho mỗi điểm dữ liệu.

Khi các centroid là cố định, bài toán tìm label vector cho toàn bộ dữ liệu có thể được chia nhỏ thành bài toán tìm label vector cho từng điểm dữ liệu $\mathbf{x}_i$ như sau:

$$\mathbf{y}_i = \argmin_{\mathbf{y}_i} \frac{1}{N}\sum_{j=1}^K y_{ij}\|\mathbf{x}_i - \mathbf{m}_j\|_2^2 \tag{10.5}$$

thỏa mãn:

$$y_{ij} \in \{0, 1\}, \forall j; \sum_{j=1}^K y_{ij} = 1$$

Vì chỉ có một phần tử của label vector $\mathbf{y}_i$ bằng 1 nên bài toán (10.5) chính là bài toán đi tìm centroid gần điểm $\mathbf{x}_i$ nhất: $j = \argmin_j \|\mathbf{x}_i - \mathbf{m}_j\|_2^2$.

Vì $\|\mathbf{x}_i - \mathbf{m}_j\|_2^2$ chính là bình phương khoảng cách Euclid từ điểm $\mathbf{x}_i$ tới centroid $\mathbf{m}_j$, ta có thể kết luận rằng **mỗi điểm $\mathbf{x}_i$ thuộc vào cluster có centroid gần nó nhất!** Từ đó ta có thể suy ra label vector của từng điểm dữ liệu.

**Cố định Y, tìm M**

**Giả sử đã tìm được cluster cho từng điểm, hãy tìm centroid mới cho mỗi cluster để hàm mất mát đạt giá trị nhỏ nhất.**

Một khi label vector cho từng điểm dữ liệu đã được xác định, bài toán tìm centroid cho mỗi cluster được rút gọn thành

$$\mathbf{m}_j = \argmin_{\mathbf{m}_j} \frac{1}{N}\sum_{i=1}^N y_{ij}\|\mathbf{x}_i - \mathbf{m}_j\|_2^2. \tag{10.6}$$

Tới đây, ta có thể tìm nghiệm bằng phương pháp giải phương trình đạo hàm bằng không, vì hàm cần tối ưu là một hàm liên tục và có đạo hàm xác định tại mọi điểm $\mathbf{m}_j$.

Đặt $l(\mathbf{m}_j)$ là hàm bên trong dấu argmin trong 10.6, ta cần giải phương trình

$$\nabla_{\mathbf{m}_j} l(\mathbf{m}_j) = \frac{2}{N}\sum_{i=1}^N y_{ij}(\mathbf{m}_j - \mathbf{x}_i) = \mathbf{0} \Leftrightarrow \mathbf{m}_j\sum_{i=1}^N y_{ij} = \sum_{i=1}^N y_{ij}\mathbf{x}_i \Leftrightarrow \mathbf{m}_j = \frac{\sum_{i=1}^N y_{ij}\mathbf{x}_i}{\sum_{i=1}^N y_{ij}} \tag{10.7}$$

Nếu để ý một chút, chúng ta sẽ thấy rằng *mẫu số* chính là *phép đếm* *số lượng* các điểm dữ liệu trong cluster $j$.

Còn *tử số* chính là *tổng* các điểm dữ liệu trong cluster $j$.

**$\mathbf{m}_j$ là trung bình cộng (mean) của các điểm trong cluster $j$.**

Tên gọi $K$-*means clustering* cũng xuất phát từ đây.

### 10.2.3 Tóm tắt thuật toán

Tới đây, ta có thể tóm tắt thuật toán $K$-means clustering như sau.

<CalloutBox type="note" badge="Algorithm · Thuật toán" title="Thuật toán 10.1: K-means clustering">

***Đầu vào:*** *Ma trận dữ liệu $\mathbf{X} \in \mathbb{R}^{d \times N}$ và số lượng cluster cần tìm $K < N$.*

***Đầu ra:*** *Ma trận các centroid $\mathbf{M} \in \mathbb{R}^{d \times K}$ và ma trận label $\mathbf{Y} \in \mathbb{R}^{N \times K}$.*

1. *Chọn $K$ điểm bất kỳ trong training set làm các centroid ban đầu.*
2. *Phân mỗi điểm dữ liệu vào cluster có centroid gần nó nhất.*
3. *Nếu việc phân nhóm dữ liệu vào từng cluster ở bước 2 không thay đổi so với vòng lặp trước nó thì ta dừng thuật toán.*
4. *Cập nhật centroid cho từng cluster bằng cách lấy trung bình cộng của tất cả các điểm dữ liệu đã được gán vào cluster đó sau bước 2.*
5. *Quay lại bước 2.*

</CalloutBox>

Thuật toán này được đảm bảo sẽ hội tụ sau một số hữu hạn vòng lặp.

Thật vậy, vì hàm mất mát là một số dương và sau mỗi bước 2 hoặc 4, giá trị của hàm mất mát bị giảm đi.

Vậy, dãy số biểu diễn giá trị của hàm mất mát sau mỗi bước là một đại lượng không tăng và bị chặn dưới, điều này chỉ ra rằng dãy số này phải hội tụ.

Để ý thêm nữa, số lượng cách phân nhóm cho toàn bộ dữ liệu là hữu hạn (khi số cluster $K$ là cố định) nên đến một lúc nào đó, hàm mất mát sẽ không thể thay đổi, và chúng ta có thể dừng thuật toán tại đây.

Nếu tồn tại một cluster không chứa điểm nào, mẫu số trong (10.7) sẽ bằng không, và phép chia sẽ không thực hiện được.

Vì vậy, $K$ điểm bất kỳ trong training set được chọn làm các centroid ban đầu ở Bước 1 để đảm bảo rằng mỗi cluster có ít nhất một điểm.

Trong quá trình huấn luyện, nếu tồn tại một cluster không chứa điểm nào, có hai cách giải quyết.

Cách thứ nhất là bỏ đi cluster đó và giảm $K$ đi một.

Cách thứ hai là thay centroid của cluster đó bằng một điểm bất kỳ trong training set, chẳng hạn, điểm xa centroid hiện tại của nó nhất.

## 10.3 Ví dụ trên Python {#vi-du-python}

### 10.3.1 Giới thiệu bài toán

Chúng ta sẽ làm một ví dụ đơn giản.

Trước hết, ta tạo centroid và dữ liệu cho từng cluster bằng cách lấy mẫu theo phân phối chuẩn có kỳ vọng là centroid của cluster đó và ma trận hiệp phương sai là ma trận đơn vị.

Ở đây, hàm `cdist` trong `scipy.spatial.distance` được dùng để tính khoảng cách giữa các cặp điểm trong hai tập hợp một cách hiệu quả[^3].

Dữ liệu được tạo bằng cách lấy ngẫu nhiên 500 điểm cho mỗi cluster theo phân phối chuẩn có kỳ vọng lần lượt là $(2, 2)$, $(8, 3)$ và $(3, 6)$, ma trận hiệp phương sai giống nhau và là ma trận đơn vị.

```python
from __future__ import print_function
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import random
np.random.seed(18)

means = [[2, 2], [8, 3], [3, 6]]
cov = [[1, 0], [0, 1]]
N = 500
X0 = np.random.multivariate_normal(means[0], cov, N)
X1 = np.random.multivariate_normal(means[1], cov, N)
X2 = np.random.multivariate_normal(means[2], cov, N)

X = np.concatenate((X0, X1, X2), axis = 0)
K = 3 # 3 clusters
original_label = np.asarray([0]*N + [1]*N + [2]*N).T
```

### 10.3.2 Các hàm số cần thiết cho K-means clustering

Trước khi viết thuật toán chính $K$-means clustering, ta cần viết một số hàm phụ trợ:

1. `kmeans_init_centroids` để khởi tạo các centroids ban đầu.
2. `kmeans_assign_labels` để tìm label mới cho các điểm khi cố định các centroid.
3. `kmeans_update_centroids` để cập nhật các centroid khi biết label của mỗi điểm dữ liệu.
4. `has_converged` để kiểm tra điều kiện dừng của thuật toán.

```python
def kmeans_init_centroids(X, k):
    # randomly pick k rows of X as initial centroids
    return X[np.random.choice(X.shape[0], k, replace=False)]

def kmeans_assign_labels(X, centroids):
    # calculate pairwise distances btw data and centroids
    D = cdist(X, centroids)
    # return index of the closest centroid
    return np.argmin(D, axis = 1)

def has_converged(centroids, new_centroids):
    # return True if two sets of centroids are the same
    return (set([tuple(a) for a in centroids]) ==
        set([tuple(a) for a in new_centroids]))

def kmeans_update_centroids(X, labels, K):
    centroids = np.zeros((K, X.shape[1]))
    for k in range(K):
        # collect all points that are assigned to the k-th cluster
        Xk = X[labels == k, :]
        centroids[k,:] = np.mean(Xk, axis = 0) # then take average
    return centroids
```

Phần chính của $K$-*means clustering*:

```python
def kmeans(X, K):
    centroids = [kmeans_init_centroids(X, K)]
    labels = []
    it = 0
    while True:
        labels.append(kmeans_assign_labels(X, centroids[-1]))
        new_centroids = kmeans_update_centroids(X, labels[-1], K)
        if has_converged(centroids[-1], new_centroids):
            break
        centroids.append(new_centroids)
        it += 1
    return (centroids, labels, it)
```

Áp dụng thuật toán vừa viết vào dữ liệu ban đầu, hiển thị kết quả cuối cùng.

```python
(centroids, labels, it) = kmeans(X, K)
print('Centers found by our algorithm:\n', centroids[-1])
kmeans_display(X, labels[-1])
```

Kết quả:

```text
Centers found by our algorithm:
[[ 1.9834967   1.96588127]
 [ 3.0270278   5.95686115]
 [ 8.07476866  3.01494931]]
```

<FigRef figs="10.2">Hình 10.2</FigRef> minh họa thuật toán $K$-*means clustering* trên tập dữ liệu này sau một số vòng lặp.

Ta nhận thấy rằng centroid và các vùng *lãnh thổ* của chúng thay đổi qua các vòng lặp và hội tụ sau chỉ sáu vòng lặp.

Từ kết quả này chúng ta thấy rằng thuật toán $K$-*means clustering* làm việc khá thành công, các centroid tìm được gần với các centroid ban đầu, và các nhóm dữ liệu được phân ra gần như hoàn hảo (một vài điểm gần ranh giới giữa hai cluster xanh có thể đã lẫn vào nhau).

<figure id="fig-10-2">
  <img src="/figures/ch10/fig-10-2.jpg" alt="Hình 10.2 Thuật toán K-means clustering qua các vòng lặp">
  <figcaption><strong>Hình 10.2:</strong> Thuật toán <em>K-means clustering</em> qua các vòng lặp.</figcaption>
</figure>

### 10.3.3 Kết quả tìm được bằng thư viện scikit-learn

Để kiểm tra thêm, chúng ta hãy so sánh kết quả trên với kết quả thu được bằng cách sử dụng thư viện scikit-learn.

```python
from sklearn.cluster import KMeans
model = KMeans(n_clusters=3, random_state=0).fit(X)
print('Centers found by scikit-learn:')
print(model.cluster_centers_)
pred_label = model.predict(X)
kmeans_display(X, pred_label)
```

Kết quả:

```text
Centroids found by scikit-learn:
[[ 8.0410628   3.02094748]
 [ 2.99357611  6.03605255]
 [ 1.97634981  2.01123694]]
```

Ta nhận thấy rằng các centroid tìm được cũng rất gần với kết quả kỳ vọng.

Từ các centroid này, cluster của mỗi điểm dữ liệu cũng dễ dàng được suy ra.

Tiếp theo, chúng ta cùng xem xét ba ứng dụng đơn giản của $K$-means clustering.

## 10.4 Phân nhóm chữ số viết tay {#phan-nhom-chu-so}

### 10.4.1 Bộ cơ sở dữ liệu MNIST

MNIST [LCB10] là bộ cơ sở dữ liệu lớn nhất về chữ số viết tay và được sử dụng trong hầu hết các thuật toán phân lớp hình ảnh.

MNIST bao gồm hai tập con: training set có tổng cộng 60 nghìn mẫu khác nhau về chữ số viết tay từ 0 đến 9, test set có 10 nghìn mẫu khác nhau.

Tất cả đều đã được gán nhãn.

<FigRef figs="10.3">Hình 10.3</FigRef> hiển thị 200 mẫu được trích ra từ MNIST.

<figure id="fig-10-3">
  <img src="/figures/ch10/fig-10-3.jpg" alt="Hình 10.3 200 mẫu ngẫu nhiên trong MNIST">
  <figcaption><strong>Hình 10.3:</strong> 200 mẫu ngẫu nhiên trong bộ cơ sở dữ liệu MNIST.</figcaption>
</figure>

Mỗi bức ảnh là một ảnh xám (chỉ có một channel), có kích thước $28 \times 28$ pixel (tổng cộng 784 pixel).

Mỗi pixel mang một giá trị là một số tự nhiên từ 0 đến 255.

Các pixel màu đen có giá trị bằng không, các pixel càng trắng thì có giá trị càng cao, nhưng không quá 255.

<FigRef figs="10.4">Hình 10.4</FigRef> là một ví dụ về chữ số 7 và giá trị các pixel của nó.

*Vì mục đích hiển thị ma trận pixel ở bên phải, bức ảnh kích thước $28 \times 28$ ban đầu đã được resize về kích thước $14 \times 14$.*

<figure id="fig-10-4">
  <img src="/figures/ch10/fig-10-4.jpg" alt="Hình 10.4 Chữ số 7 và giá trị các pixel">
  <figcaption><strong>Hình 10.4:</strong> Ví dụ về chữ số 7 và giá trị các pixel của nó.</figcaption>
</figure>

### 10.4.2 Bài toán phân nhóm giả định

**Bài toán: Giả sử rằng ta không biết nhãn của các chữ số này, hãy phân các bức ảnh gần giống nhau về một nhóm.**

Bài toán này có thể được giải quyết bằng $K$-means clustering.

Mỗi bức ảnh được coi là một điểm dữ liệu.

Vector đặc trưng của một bức ảnh đơn giản là vector cột cỡ $784 \times 1$ thu được bằng cách *chồng* các cột của bức ảnh ban đầu lên nhau.

### 10.4.3 Làm việc trên Python

Để tải về MNIST, chúng ta có thể dùng trực tiếp một hàm số trong scikit-learn như sau.

```python
from __future__ import print_function
import numpy as np
from sklearn.datasets import fetch_mldata

data_dir = '../../data' # path to your data folder
mnist = fetch_mldata('MNIST original', data_home=data_dir)
print("Shape of minst data:", mnist.data.shape)
```

Kết quả:

```text
Shape of minst data: (70000, 784)
```

`shape` của ma trận dữ liệu `mnist.data` là `(70000, 784)` tức có 70000 mẫu, mỗi mẫu có kích thước 784.

Chú ý rằng trong scikit-learn, mỗi điểm dữ liệu thường được lưu dưới dạng một vector hàng.

Tiếp theo, chúng ta lấy ra ngẫu nhiên 10000 mẫu và thực hiện $K$-means cluster trên tập con này.

```python
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
K = 10 # number of clusters
N = 10000
X = mnist.data[np.random.choice(mnist.data.shape[0], N)]
kmeans = KMeans(n_clusters=K).fit(X)
pred_label = kmeans.predict(X)
```

Sau khi thực hiện đoạn code trên, các centroid được lưu trong biến `kmeans.cluster_centers_`, label của mỗi điểm dữ liệu được lưu trong biến `pred_label`.

<FigRef figs="10.5">Hình 10.5</FigRef> hiển thị các centroid tìm được và 20 mẫu ngẫu nhiên được phân vào mỗi cluster tương ứng.

Mỗi hàng tương ứng với một cluster, cột đầu tiên có nền xanh bên trái là các centroid tìm được (màu đỏ hơn là các pixel có giá trị cao hơn).

Chúng ta thấy rằng các centroid đều hoặc là giống với một chữ số nào đó, hoặc là kết hợp của hai/ba chữ số nào đó.

Ví dụ, centroid ở hàng thứ 4 là sự kết hợp của các số 4, 7, 9; ở hàng thứ 7 là kết hợp của chữ số 7, 8 và 9.

<figure id="fig-10-5">
  <img src="/figures/ch10/fig-10-5.jpg" alt="Hình 10.5 Centroid và 20 điểm ngẫu nhiên mỗi cluster">
  <figcaption><strong>Hình 10.5:</strong> Hiển thị các centroid (cột đầu) và 20 điểm ngẫu nhiên được phân vào từng cluster. Các chữ số trên mỗi hàng thuộc vào cùng một cluster.</figcaption>
</figure>

Quan sát thấy các bức ảnh lấy ra ngẫu nhiên từ mỗi cluster trông không thực sự giống nhau.

Lý do có thể là những bức ảnh này ở xa các centroid mặc dù centroid đó đã là gần nhất.

Như vậy $K$-means clustering làm việc chưa thực sự tốt trong trường hợp này.

Tuy nhiên, chúng ta vẫn có thể khai thác một số thông tin hữu ích sau khi thực hiện thuật toán này.

Thay vì chọn ngẫu nhiên các bức ảnh trong mỗi cluster, ta chọn 20 bức ảnh gần centroid của mỗi cluster nhất, vì càng gần centroid thì độ tin cậy càng cao.

Hãy quan sát <FigRef figs="10.6">Hình 10.6</FigRef>.

Ta có thể thấy dữ liệu trong mỗi hàng khá giống nhau và giống với centroid ở cột đầu tiên bên trái.

Có một vài quan sát thú vị có thể rút ra từ đây:

<figure id="fig-10-6">
  <img src="/figures/ch10/fig-10-6.jpg" alt="Hình 10.6 Centroid và 20 điểm gần centroid nhất">
  <figcaption><strong>Hình 10.6:</strong> Hiển thị các centroid (cột đầu) và 20 điểm gần centroid nhất được phân vào từng cluster. Các chữ số trên mỗi hàng thuộc vào cùng một cluster.</figcaption>
</figure>

1. Có hai kiểu viết chữ số 1–thẳng và chéo. Và $K$-means clustering nghĩ rằng đó là hai chữ số khác nhau. Điều này là dễ hiểu vì $K$-means clustering là một thuật toán unsupervised learning. Nếu có sự can thiệp của con người, chúng có thể được nhóm lại thành một.
2. Ở hàng thứ chín, chữ số 4 và 9 được phân vào cùng một cluster. Sự thật là hai chữ số này khá giống nhau. Điều tương tự xảy ra đối với hàng thứ bảy với các chữ số 7, 8, 9. $K$-means clustering có thể được áp dụng để tiếp tục phân nhỏ các cluster đó.

Trong clustering có một kỹ thuật thường được sử dụng là *clustering phân tầng* (*hierarchical clustering* [Ble08]).

Có hai loại hierarchical clustering:

- **Agglomerative** tức "đi từ dưới lên". Ban đầu coi một vài điểm dữ liệu gần nhau là một cluster, sau đó các cặp cluster gần giống nhau được gộp lại làm một cluster lớn hơn. Ở đây, sự giống nhau của hai cluster có thể được xác định dựa trên khoảng cách giữa hai centroid tương ứng. Cụ thể hơn, ban đầu ta chọn $K$ là một số lớn gần bằng số điểm dữ liệu. Sau khi thực hiện $K$-means clustering lần đầu, các cluster gần nhau được ghép lại thành một cluster. Sau bước này, ta được một số lượng cluster nhỏ hơn. Ta tiếp tục làm $K$-means clustering với điểm khởi tạo là centroid của các nhóm vừa thu được. Lặp lại quá trình này đến khi nhận được kết quả chấp nhận được.
- **Divisive** tức "đi từ trên xuống". Ban đầu coi tất cả các điểm dữ liệu thuộc cùng một cluster, sau đó chia nhỏ mỗi cluster bằng một thuật toán clustering nào đó. Việc này có thể được thực hiện bằng cách ban đầu chọn một số $K$ nhỏ làm số lượng cluster, sau đó trong mỗi cluster thu được, ta tiếp tục làm $K$-means clustering. Tiếp tục quá trình cho tới khi được kết quả chấp nhận được.

## 10.5 Tách vật thể trong ảnh {#tach-vat-the}

$K$-means clustering có thể được áp dụng vào một bài toán xử lý ảnh khác, bài toán *tách vật thể trong ảnh* (*object segmentation*).

Cho bức ảnh như trong <FigRef figs="10.7">Hình 10.7</FigRef>, hãy xây dựng một thuật toán tự động nhận ra vùng khuôn mặt và tách nó ra.

<figure id="fig-10-7">
  <img src="/figures/ch10/fig-10-7.jpg" alt="Hình 10.7 Ảnh gốc để tách vật thể">
  <figcaption><strong>Hình 10.7:</strong> Ảnh: Trọng Vũ (<a href="https://goo.gl/9D8aXW">https://goo.gl/9D8aXW</a>).</figcaption>
</figure>

Bức ảnh có ba màu chủ đạo: hồng ở khăn và môi; đen ở mắt, tóc, và hậu cảnh; màu da ở vùng còn lại của khuôn mặt.

Ảnh này khá rõ nét và các vùng được phân biệt rõ ràng bởi màu sắc nên chúng ta có thể áp dụng thuật toán $K$-means clustering.

Thuật toán này sẽ phân các pixel ảnh thành ba cluster, cluster chứa phần khuôn mặt có thể được chọn, có thể bằng tay.

Đây là một bức ảnh màu, mỗi điểm ảnh sẽ được biểu diễn bởi ba giá trị tương ứng với màu Red, Green, và Blue, mỗi giá trị này cũng là một số tự nhiên không vượt quá 255.

Nếu coi mỗi pixel là một điểm dữ liệu mô tả bởi một vectơ ba chiều chứa các giá trị này, sau đó áp dụng thuật toán $K$-means clustering, chúng ta có thể có kết quả mong muốn.

### 10.5.1 Làm việc trên Python

**Khai báo thư viện và load bức ảnh:**

```python
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
img = mpimg.imread('girl3.jpg')
plt.imshow(img)
imgplot = plt.imshow(img)
plt.axis('off')
plt.show()
```

**Biến đổi bức ảnh thành 1 ma trận mà mỗi hàng là 1 pixel với 3 giá trị màu**

```python
X = img.reshape((img.shape[0]*img.shape[1], img.shape[2]))
```

Phần còn lại của source code có thể được tìm thấy tại <https://goo.gl/Tn6Gec>.

Sau khi tìm được các cluster, giá trị của mỗi pixel được thay bằng giá trị của centroid tương ứng.

Kết quả được minh họa trên <FigRef figs="10.8">Hình 10.8</FigRef>.

Ba màu đỏ, đen, và màu da đã được phân nhóm khá thành công.

Và khuôn mặt có thể được tách ra từ phần có màu da (và vùng bên trong nó).

Như vậy, $K$-means clustering tạo ra một kết quả chấp nhận được cho bài toán này.

<figure id="fig-10-8">
  <img src="/figures/ch10/fig-10-8.jpg" alt="Hình 10.8 Kết quả tách vật thể">
  <figcaption><strong>Hình 10.8:</strong> Kết quả nhận được sau khi thực hiện K-means clustering cho các điểm dữ liệu. Có ba cluster tương ứng với ba màu đỏ, hồng, đen.</figcaption>
</figure>

## 10.6 Image Compression (nén ảnh và nén dữ liệu nói chung) {#image-compression}

Trước hết, xét đoạn code dưới đây.

```python
for K in [5, 10, 15, 20]:
    kmeans = KMeans(n_clusters=K).fit(X)
    label = kmeans.predict(X)

    img4 = np.zeros_like(X)
    # replace each pixel by its centroid
    for k in range(K):
        img4[label == k] = kmeans.cluster_centroids_[k]
    # reshape and display output image
    img5 = img4.reshape((img.shape[0], img.shape[1], img.shape[2]))
    plt.imshow(img5, interpolation='nearest')
    plt.axis('off')
    plt.show()
```

Giải thích: Để ý thấy rằng mỗi một pixel có thể nhận một trong số $256^3 = 16,777,216$ (16 triệu màu).

Đây là một số rất lớn (tương đương với 24 bit cho một điểm ảnh).

Nếu ta muốn lưu mỗi điểm ảnh với một số bit nhỏ hơn và chấp nhận mất dữ liệu ở một mức nào đó, $K$-means clustering là một giải pháp đơn giản cho việc này.

Trong bài toán segmentation phía trên, có ba cluster, và mỗi một điểm ảnh sau khi xử lý sẽ được biểu diễn bởi một số tương ứng với một cluster.

Tuy nhiên, chất lượng bức ảnh rõ ràng đã giảm đi nhiều.

Trong đoạn code trên đây, ta đã làm một thí nghiệm nhỏ với số lượng cluster được tăng lên 5, 10, 15, 20.

Sau khi tìm được centroid cho mỗi cluster, giá trị của một điểm ảnh được thay bằng giá trị của centroid tương ứng.

Kết quả được cho trên <FigRef figs="10.9">Hình 10.9</FigRef>.

Ta có thể quan sát thấy rằng khi số lượng cluster tăng lên, chất lượng bức ảnh đã được cải thiện.

Để nén bức ảnh này, ta chỉ cần lưu $K$ centroid tìm được và label của mỗi điểm ảnh.

<figure id="fig-10-9">
  <img src="/figures/ch10/fig-10-9.jpg" alt="Hình 10.9 Chất lượng nén ảnh với số cluster khác nhau">
  <figcaption><strong>Hình 10.9:</strong> Chất lượng nén ảnh với số lượng cluster khác nhau.</figcaption>
</figure>

## 10.7 Thảo luận {#thao-luan}

### 10.7.1 Hạn chế của K-means clustering

- **Số lượng cluster $K$ cần được xác định trước.** Trong thực tế, nhiều trường hợp chúng ta không xác định được giá trị này. Bạn đọc có thể tham khảo một cách giúp xác định giá trị $K$ này có tên là elbow method (<https://goo.gl/euYhpK>).
- **Nghiệm cuối cùng phụ thuộc vào các centroid được khởi tạo ban đầu.** Trong thuật toán này, hàm khởi tạo `kmeans_init_centroids` chọn ngẫu nhiên $K$ điểm từ tập dữ liệu làm các centroid ban đầu. Thêm nữa, thuật toán $K$-means clustering không đảm bảo tìm được nghiệm tối ưu toàn cục, nên nghiệm cuối cùng phụ thuộc rất nhiều vào các centroid được khởi tạo ban đầu. <FigRef figs="10.10">Hình 10.10</FigRef> thể hiện các kết quả khác nhau khi các centroid được khởi tạo khác nhau. Ta cũng thấy rằng trường hợp (a) và (b) cho kết quả tốt, trong khi kết quả thu được ở trường hợp (c) không thực sự tốt. Một điểm nữa có thể rút ra là số lượng vòng lặp tới khi thuật toán hội tụ cũng khác nhau. Trường hợp (a) và (b) cùng cho kết quả tốt nhưng (b) chạy trong thời gian gần gấp đôi. Một kỹ thuật giúp hạn chế nghiệm xấu như trường hợp (c) là chạy thuật toán $K$-means clustering nhiều lần với các centroid được khởi tạo khác nhau và chọn ra lần chạy cho giá trị hàm mất mát thấp nhất[^4]. Ngoài ra, [KA04], Kmeans++ [AV07, BMV⁺12] cũng là một vài thuật toán nổi tiếng giúp chọn các centroid ban đầu.

<figure id="fig-10-10">
  <img src="/figures/ch10/fig-10-10.jpg" alt="Hình 10.10 Khởi tạo khác nhau cho nghiệm khác nhau">
  <figcaption><strong>Hình 10.10:</strong> Các giá trị khởi tạo ban đầu khác nhau dẫn đến các nghiệm khác nhau.</figcaption>
</figure>

- **Các cluster cần có số lượng điểm gần bằng nhau.** <FigRef figs="10.11">Hình 10.11a</FigRef> minh họa kết quả khi các cluster có số lượng điểm chênh lệch. Trong trường hợp này, nhiều điểm lẽ ra thuộc cluster xanh lam đã bị phân nhầm vào cluster xanh lục.
- **Các cluster cần có dạng hình tròn (cầu)** Khi các cluster vẫn tuân theo phân phối chuẩn nhưng ma trận hiệp phương sai không tỉ lệ với ma trận đơn vị, các cluster sẽ có dạng không phải là tròn (hoặc cầu trong không gian nhiều chiều). Khi đó, $K$-means clustering cũng không hoạt động hiệu quả. Lý do chính là vì $K$-means clustering quyết định cluster của một điểm dữ liệu dựa trên khoảng cách Euclid của nó tới các centroid. Trong trường hợp này, Gaussian mixture models (GMM) [Rey15] có thể cho kết quả tốt hơn[^5]. Trong GMM, mỗi cluster được giả sử tuân theo một phân phối chuẩn với ma trận hiệp phương sai không nhất thiết tỉ lệ với ma trận đơn vị. Ngoài các centroid, các ma trận hiệp phương sai cũng là các biến cần tối ưu trong GMM.

<figure id="fig-10-11">
  <img src="/figures/ch10/fig-10-11.jpg" alt="Hình 10.11 K-means kém khi cluster lệch số lượng hoặc không tròn">
  <figcaption><strong>Hình 10.11:</strong> <em>K-means clustering</em> hoạt động không thực sự tốt trong trường hợp các cluster có số lượng phần tử chênh lệch hoặc các cluster không có dạng hình tròn (cầu).</figcaption>
</figure>

- **Khi một cluster bị bao bọc bởi một cluster khác** <FigRef figs="10.12">Hình 10.12</FigRef> là một ví dụ kinh điển về việc $K$-means clustering không thể phân cụm dữ liệu. Một cách tự nhiên, chúng ta sẽ phân dữ liệu ra thành bốn cluster: mắt trái, mắt phải, miệng, xung quanh mặt. Nhưng vì mắt và miệng nằm trong khuôn mặt nên $K$-means clustering cho kết quả không chính xác. Với dữ liệu như trong ví dụ này, spectral clustering [VL07, NJW02] sẽ cho kết quả tốt hơn. Spectral clustering cũng coi các điểm gần nhau tạo thành một cluster, nhưng không giả sử về một centroid chung cho cả cluster. Spectral clustering được thực hiện dựa trên một đồ thị vô hướng với đỉnh là các điểm dữ liệu và cạnh được nối giữa các điểm gần nhau, mỗi cạnh được đánh trọng số là một hàm của khoảng cách giữa hai điểm.

<figure id="fig-10-12">
  <img src="/figures/ch10/fig-10-12.jpg" alt="Hình 10.12 K-means phân nhóm sai khi cluster lồng nhau">
  <figcaption><strong>Hình 10.12:</strong> Một ví dụ về việc K-means clustering phân nhóm sai.</figcaption>
</figure>

### 10.7.2 Các ứng dụng khác của K-means clustering

Mặc dù có những hạn chế, $K$-means clustering vẫn cực kỳ quan trọng trong machine learning và là nền tảng cho nhiều thuật toán phức tạp khác.

Dưới đây là một vài ứng dụng khác của $K$-means clustering.

1. Cách thay một điểm dữ liệu bằng centroid tương ứng là một trong số các kỹ thuật có tên chung là *Vector Quantization – VQ* [AM93]. Không chỉ trong nén dữ liệu, VQ còn được kết hợp với Bag-of-Words [LSP06] áp dụng rộng rãi trong các thuật toán xây dựng vector đặc trưng cho các bài toán phân loại.
2. Ngoài ra, VQ còn được áp dụng trong các bài toán tìm kiếm trong cơ sở dữ liệu lớn. Khi lượng điểm dữ liệu rất lớn, việc tìm kiếm trở nên cực kỳ quan trọng. Khó khăn chính của việc này là làm thế nào có thể tìm kiếm một cách nhanh chóng trong lượng dữ liệu khổng lồ đó. Ý tưởng cơ bản là sử dụng các thuật toán clustering để phân các điểm dữ liệu thành nhiều nhóm nhỏ và xấp xỉ mỗi điểm dữ liệu bằng centroid tương ứng. Khi tìm điểm gần nhất của một điểm *truy vấn* (*query*), thay vì tính khoảng cách giữa điểm truy vấn đó đến từng điểm trong cơ sở dữ liệu, ta sẽ chỉ cần tính khoảng cách từ điểm đó tới các centroid (số lượng nhỏ hơn). Sau đó trả về các điểm được phân vào centroid đó. Bạn đọc có thể đọc thêm các bài báo nổi tiếng gần đây về vấn đề này: Product Quantization [JDS11], Cartesian k-means [NF13, JDJ17]. Composite Quantization [ZDW14], Additive Quantization [BL14].

Source code cho chương này có thể được tìm thấy tại <https://goo.gl/QgW5f2>.

### 10.7.3 Đọc thêm

1. *Clustering documents using k-means–scikit-learn* (<https://goo.gl/y4xsy2>).
2. *Voronoi Diagram - Wikipedia* (<https://goo.gl/v8WQEv>).
3. *Cluster centroid initialization algorithm for K-means clustering* (<https://goo.gl/hBdody>).
4. *Visualizing K-Means Clustering* (<https://goo.gl/ULbpUM>).
5. *Visualizing K-Means Clustering - Standford* (<https://goo.gl/idzR2i>).

[^1]: Để cho thống nhất, từ cluster sẽ được sử dụng thay thế cho nhóm/cụm. Các thuật ngữ tiếng Anh từ đây cũng được sử dụng thường xuyên hơn.
[^2]: Voronoi diagram–Wikipedia (<https://goo.gl/xReCW8>).
[^3]: việc xây dựng hàm số này không sử dụng thư viện đã được thảo luận kỹ trong Chương 9
[^4]: KMeans–scikit-learn (<https://goo.gl/5KavVn>).
[^5]: Đọc thêm: *Gaussian mixture models*–Wikipedia (<https://goo.gl/GzdauR>).
