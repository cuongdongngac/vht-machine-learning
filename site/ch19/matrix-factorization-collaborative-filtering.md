---
title: "Chương 19: Matrix factorization collaborative filtering"
description: "Chương 19: Matrix factorization collaborative filtering — low-rank factorization, gradient descent, MovieLens 100k."
---

# Chương 19: Matrix factorization collaborative filtering

## 19.1 Giới thiệu {#gioi-thieu}

Trong Chương 18, chúng ta đã làm quen với những kỹ thuật gợi ý *item* dựa trên hành vi của các *user* hoặc *item* lân cận. Trong chương này, chúng ta cùng tìm hiểu một kỹ thuật gợi ý *item* khác dựa trên bài toán *phân tích ma trận thành nhân tử* (*matrix factorization* hoặc *matrix decomposition*). Phương pháp này được gọi là *matrix factorization collaborative filtering* (MFCF) [KBV09].

Nhắc lại rằng trong content-based recommendation systems, mỗi *item* được mô tả bằng một vector $\mathbf{x}$ được gọi là *item profile*. Trong phương pháp đó, ta cần tìm một vector hệ số $\mathbf{w}$ tương ứng với mỗi *user* sao cho *rating* đã biết mà *user* đó cho *item* xấp xỉ với

$$y \approx \mathbf{w}^T\mathbf{x} = \mathbf{x}^T\mathbf{w} \tag{19.1}$$

Với cách làm này, ma trận utility $\mathbf{Y}$, *giả sử đã được điền hết*, sẽ xấp xỉ với:

$$\mathbf{Y} \approx \begin{bmatrix} \mathbf{x}_1^T\mathbf{w}_1 & \mathbf{x}_1^T\mathbf{w}_2 & \dots & \mathbf{x}_1^T\mathbf{w}_N \\ \mathbf{x}_2^T\mathbf{w}_1 & \mathbf{x}_2^T\mathbf{w}_2 & \dots & \mathbf{x}_2^T\mathbf{w}_N \\ \dots & \dots & \ddots & \dots \\ \mathbf{x}_M^T\mathbf{w}_1 & \mathbf{x}_M^T\mathbf{w}_2 & \dots & \mathbf{x}_M^T\mathbf{w}_N \end{bmatrix} = \begin{bmatrix} \mathbf{x}_1^T \\ \mathbf{x}_2^T \\ \dots \\ \mathbf{x}_M^T \end{bmatrix} \begin{bmatrix} \mathbf{w}_1 & \mathbf{w}_2 & \dots & \mathbf{w}_N \end{bmatrix} = \mathbf{X}^T\mathbf{W} \tag{19.2}$$

với $M, N$ lần lượt là số lượng *item* và *user*. Chú ý rằng trong content-based collaborative filtering, $\mathbf{x}$ được xây dựng dựa trên thông tin mô tả của *item*, quá trình xây dựng này độc lập với quá trình đi tìm hệ số phù hợp cho mỗi *user*. Như vậy, việc xây dựng *item profile* đóng vai trò rất quan trọng và có ảnh hưởng trực tiếp lên hiệu năng của mô hình. Thêm nữa, việc xây dựng từng mô hình riêng lẻ cho mỗi *user* dẫn đến kết quả chưa thực sự tốt vì không khai thác được mối quan hệ giữa các *user*.

<figure id="fig-19-1">
  <img src="/figures/ch19/fig-19-1.jpg" alt="Hình 19.1 Matrix factorization">
  <figcaption><strong>Hình 19.1:</strong> Matrix factorization. Ma trận utility <strong>Y</strong> ∈ ℝ<sup>M×N</sup> được phân tích thành tích của hai ma trận <strong>X</strong> ∈ ℝ<sup>K×M</sup> và <strong>W</strong> ∈ ℝ<sup>K×N</sup>.</figcaption>
</figure>

Bây giờ, giả sử rằng ta không cần xây dựng từ trước các *item profile* $\mathbf{x}$ mà vector đặc trưng cho mỗi *item* này có thể *được huấn luyện đồng thời* với mô hình của mỗi *user* (ở đây là một vector hệ số). Điều này nghĩa là, biến số trong bài toán tối ưu là cả $\mathbf{X}$ và $\mathbf{W}$; trong đó, $\mathbf{X}$ là ma trận của toàn bộ *item profile*, mỗi cột tương ứng với một *item*, $\mathbf{W}$ là ma trận của toàn bộ *user model*, mỗi cột tương ứng với một *user*.

Với cách làm này, chúng ta đang cố gắng xấp xỉ ma trận utility $\mathbf{Y} \in \mathbb{R}^{M \times N}$ bằng tích của hai ma trận $\mathbf{X} \in \mathbb{R}^{K \times M}$ và $\mathbf{W} \in \mathbb{R}^{K \times N}$. Thông thường, $K$ được chọn là một số nhỏ hơn rất nhiều so với $M, N$. Khi đó, cả hai ma trận $\mathbf{X}$ và $\mathbf{W}$ đều có *rank* không vượt quá $K$. Chính vì vậy, phương pháp này còn được gọi là *low-rank matrix factorization* (xem <FigRef figs="19.1">Hình 19.1</FigRef>).

Có một vài điểm cần lưu ý:

- *Ý tưởng chính* đằng sau matrix factorization cho recommendation system là tồn tại các *đặc trưng ẩn* (*latent feature*) mô tả sự liên quan giữa các *item* và các *user*. *Ví dụ*, trong hệ thống khuyến nghị các bộ phim, tính chất ẩn có thể là *hình sự, chính trị, hành động, hài*, v.v.; *cũng có thể là một sự kết hợp nào đó của các thể loại này; hoặc cũng có thể là bất cứ điều gì mà chúng ta không thực sự cần đặt tên.* Mỗi *item* sẽ mang tính chất ẩn ở một mức độ nào đó tương ứng với các hệ số trong vector $\mathbf{x}$ của nó, hệ số càng cao tương ứng với việc mang tính chất đó càng cao. Tương tự, mỗi *user* cũng sẽ có xu hướng thích những tính chất ẩn nào đó và được mô tả bởi các hệ số trong vector $\mathbf{w}$ của nó. Hệ số cao tương ứng với việc *user* thích các bộ phim có tính chất ẩn đó. Giá trị của biểu thức $\mathbf{x}^T\mathbf{w}$ sẽ cao nếu các thành phần tương ứng của $\mathbf{x}$ và $\mathbf{w}$ đều cao (và dương). Điều này nghĩa là *item* mang các tính chất ẩn mà *user* thích, vậy ta nên gợi ý *item* này cho *user* đó.
- Tại sao matrix factorization lại được xếp vào collaborative filtering? Câu trả lời đến từ việc đi tối ưu hàm mất mát mà chúng ta sẽ thảo luận ở Mục 19.2. Về cơ bản, để tìm nghiệm của bài toán tối ưu, ta phải lần lượt đi tìm $\mathbf{X}$ và $\mathbf{W}$ khi thành phần còn lại được cố định. Như vậy, mỗi cột của $\mathbf{X}$ sẽ phụ thuộc vào toàn bộ các cột của $\mathbf{W}$. Ngược lại, mỗi cột của $\mathbf{W}$ lại phụ thuộc vào toàn bộ các cột của $\mathbf{X}$. Như vậy, có những mối quan hệ ràng buộc *chằng chịt* giữa các thành phần của hai ma trận trên. Tức chúng ta cần sử dụng thông tin của tất cả để suy ra tất cả. Vậy nên phương pháp này cũng được xếp vào collaborative filtering.
- Trong các bài toán thực tế, số lượng *item* $M$ và số lượng *user* $N$ thường rất lớn. Việc tìm ra các mô hình đơn giản giúp dự đoán các *rating* cần được thực hiện một cách nhanh nhất có thể. *Neighborhood-based collaborative filtering* không yêu cầu việc huấn luyện quá nhiều, nhưng trong quá trình dự đoán, ta cần đi tìm độ *similarity* của *user* đang xét với toàn bộ các *user* còn lại rồi suy ra kết quả. Ngược lại, với *matrix factorization*, việc huấn luyện có thể hơi phức tạp một chút vì phải lặp đi lặp lại việc tối ưu một ma trận khi cố định ma trận còn lại, nhưng việc dự đoán đơn giản hơn vì ta chỉ cần lấy tích vô hướng của hai vector $\mathbf{x}^T\mathbf{w}$, mỗi vector có độ dài $K$ là một số nhỏ hơn nhiều so với $M, N$. Vì vậy, quá trình dự đoán không yêu cầu khả năng tính toán cao. Việc này khiến nó phù hợp với các mô hình có tập dữ liệu lớn.
- Thêm nữa, việc lưu trữ hai ma trận $\mathbf{X}$ và $\mathbf{W}$ yêu cầu lượng bộ nhớ nhỏ so với việc lưu toàn bộ ma trận utility và *similarity* trong neighborhood-based collaborative filtering. Cụ thể, ta cần bộ nhớ để chứa $K(M + N)$ phần tử thay vì $M^2$ hoặc $N^2$ của ma trận *similarity*.

## 19.2 Matrix factorization collaborative filtering {#matrix-factorization-cf}

### 19.2.1 Công thức xấp xỉ

Như đã đề cập, đánh giá của *user* $n$ lên *item* $m$ có thể được xấp xỉ bởi $y_{mn} = \mathbf{x}_m^T\mathbf{w}_n$. Ta cũng có thể thêm các bias vào công thức xấp xỉ này và tối ưu các bias đó. Cụ thể:

$$y_{mn} \approx \mathbf{x}_m^T\mathbf{w}_n + b_m + d_n \tag{19.3}$$

Trong đó, $b_m$ và $d_n$ lần lượt là các hệ số tự do tương ứng với *item* $m$ và *user* $n$. Vector $\mathbf{b} = [b_1, b_2, \dots, b_M]^T$ là vector bias cho các *item*, vector $\mathbf{d} = [d_1, d_2, \dots, d_N]^T$ là vector bias cho các *user*. Giống như trong neighborhood-based collaborative filtering (NBCF), các giá trị này cũng có thể được coi là các giá trị giúp chuẩn hoá dữ liệu với $\mathbf{b}$ tương ứng với item-item CF và $\mathbf{d}$ tương ứng với user-user CF. Không giống như trong NBCF, các giá trị này sẽ được tối ưu để tìm ra các giá trị giúp xấp xỉ tập huấn luyện tốt nhất. Thêm vào đó, huấn luyện cùng lúc cả $\mathbf{d}$ và $\mathbf{b}$ giúp kết hợp cả user-user CF và item-item CF vào trong một bài toán tối ưu. Vì vậy, chúng ta mong đợi rằng phương pháp này sẽ mang lại hiệu quả tốt hơn.

### 19.2.2 Hàm mất mát

Hàm mất mát cho MFCF có thể được viết như sau

$$\mathcal{L}(\mathbf{X}, \mathbf{W}, \mathbf{b}, \mathbf{d}) = \underbrace{\frac{1}{2s}\sum_{n=1}^N\sum_{m: r_{mn}=1}(\mathbf{x}_m^T\mathbf{w}_n + b_m + d_n - y_{mn})^2}_{\text{data loss}} + \underbrace{\frac{\lambda}{2}(\lVert\mathbf{X}\rVert_F^2 + \lVert\mathbf{W}\rVert_F^2)}_{\text{regularization loss}} \tag{19.4}$$

trong đó $r_{mn} = 1$ nếu *item* thứ $m$ đã được đánh giá bởi *user* thứ $n$, $s$ là số lượng *rating* trong tập huấn luyện, $y_{mn}$ là *rating* chưa chuẩn hoá[^1] của *user* thứ $n$ cho *item* thứ $m$. Thành phần thứ nhất của hàm mất mát, *data loss*, chính là trung bình sai số của mô hình. Thành phần thứ hai, *regularization loss*, là $l_2$ regularization, thành phần này giúp tránh *overfitting*[^2]. Việc tối ưu đồng thời $\mathbf{X}$, $\mathbf{W}$, $\mathbf{b}$, $\mathbf{d}$ là tương đối phức tạp. Thay vào đó, phương pháp được sử dụng là lần lượt tối ưu một trong hai cặp ($\mathbf{X}$, $\mathbf{b}$), ($\mathbf{W}$, $\mathbf{d}$) khi cố định cặp còn lại. Quá trình này được lặp đi lặp lại tới khi hàm mất mát hội tụ.

### 19.2.3 Tối ưu hàm mất mát

Khi cố định cặp ($\mathbf{X}$, $\mathbf{b}$), bài toán tối ưu cặp ($\mathbf{W}$, $\mathbf{d}$) có thể được tách thành $N$ bài toán nhỏ:

$$\mathcal{L}_1(\mathbf{w}_n, d_n) = \frac{1}{2s}\sum_{m: r_{mn}=1}(\mathbf{x}_m^T\mathbf{w}_n + b_m + d_n - y_{mn})^2 + \frac{\lambda}{2}\lVert\mathbf{w}_n\rVert_F^2 \tag{19.5}$$

Mỗi bài toán có thể được tối ưu bằng *gradient descent*. Công việc quan trọng của chúng ta là tính các đạo hàm của từng hàm mất mát nhỏ này theo $\mathbf{w}_n$ và $d_n$. Vì biểu thức trong dấu $\sum$ chỉ phụ thuộc vào các *item* đã được đánh giá bởi *user* đang xét (tương ứng với các $r_{mn} = 1$), ta có thể đơn giản (19.5) bằng cách đặt $\hat{\mathbf{X}}_n$ là ma trận con được tạo bởi các cột của $\mathbf{X}$ tương ứng với các *item* đã được đánh giá bởi *user* $n$, $\hat{\mathbf{b}}_n$ là vector bias con tương ứng, và $\hat{\mathbf{y}}_n$ là các *rating* tương ứng. Khi đó,

$$\mathcal{L}_1(\mathbf{w}_n, d_n) = \frac{1}{2s}\lVert\hat{\mathbf{X}}_n^T\mathbf{w}_n + \hat{\mathbf{b}}_n + d_n\mathbf{1} - \hat{\mathbf{y}}_n\rVert_2^2 + \frac{\lambda}{2}\lVert\mathbf{w}_n\rVert_2^2 \tag{19.6}$$

với $\mathbf{1}$ là vector với mọi phần tử bằng 1 và kích thước phù hợp. Đạo hàm của nó là

$$\nabla_{\mathbf{w}_n}\mathcal{L}_1 = \frac{1}{s}\hat{\mathbf{X}}_n(\hat{\mathbf{X}}_n^T\mathbf{w}_n + \hat{\mathbf{b}}_n + d_n\mathbf{1} - \hat{\mathbf{y}}_n) + \lambda\mathbf{w}_n \tag{19.7}$$

$$\nabla_{d_n}\mathcal{L}_1 = \frac{1}{s}\mathbf{1}^T(\hat{\mathbf{X}}_n^T\mathbf{w}_n + \hat{\mathbf{b}}_n + d_n\mathbf{1} - \hat{\mathbf{y}}_n) \tag{19.8}$$

**Công thức cập nhật cho $\mathbf{w}_n$ và $d_n$**

$$\mathbf{w}_n \leftarrow \mathbf{w}_n - \eta\left(\frac{1}{s}\hat{\mathbf{X}}_n(\hat{\mathbf{X}}_n^T\mathbf{w}_n + \hat{\mathbf{b}}_n + d_n\mathbf{1} - \hat{\mathbf{y}}_n) + \lambda\mathbf{w}_n\right) \tag{19.9}$$

$$d_n \leftarrow d_n - \eta\left(\frac{1}{s}\mathbf{1}^T(\hat{\mathbf{X}}_n^T\mathbf{w}_n + \hat{\mathbf{b}}_n + d_n\mathbf{1} - \hat{\mathbf{y}}_n)\right) \tag{19.10}$$

Tương tự như thế, mỗi cột $\mathbf{x}_m$ của $\mathbf{X}$, tức vector đặc trưng cho mỗi *item*, và $b_m$ sẽ được tìm bằng cách tối ưu bài toán

$$\mathcal{L}_2(\mathbf{x}_m, b_m) = \frac{1}{2s}\sum_{n: r_{mn}=1}(\mathbf{w}_n^T\mathbf{x}_m + d_n + b_m - y_{mn})^2 + \frac{\lambda}{2}\lVert\mathbf{x}_m\rVert_2^2 \tag{19.11}$$

Đặt $\hat{\mathbf{W}}_m$ là ma trận được tạo bằng các cột của $\mathbf{W}$ ứng với các *user* đã đánh giá *item* $m$, $\hat{\mathbf{d}}_m$ là vector con bias tương ứng, và $\hat{\mathbf{y}}_m$ là vector *rating* tương ứng. Bài toán (19.11) trở thành

$$\mathcal{L}_2(\mathbf{x}_m, b_m) = \frac{1}{2s}\lVert\hat{\mathbf{W}}_m^T\mathbf{x}_m + \hat{\mathbf{d}}_m + b_m\mathbf{1} - \hat{\mathbf{y}}_m\rVert_2^2 + \frac{\lambda}{2}\lVert\mathbf{x}_m\rVert_2^2 \tag{19.12}$$

Tương tự như trên, ta có

**Công thức cập nhật cho $\mathbf{x}_m$ và $b_m$**

$$\mathbf{x}_m \leftarrow \mathbf{x}_m - \eta\left(\frac{1}{s}\hat{\mathbf{W}}_m(\hat{\mathbf{W}}_m^T\mathbf{x}_m + \hat{\mathbf{d}}_m + b_m\mathbf{1} - \hat{\mathbf{y}}_m) + \lambda\mathbf{x}_m\right) \tag{19.13}$$

$$b_m \leftarrow b_m - \eta\left(\frac{1}{s}\mathbf{1}^T(\hat{\mathbf{W}}_m^T\mathbf{x}_m + \hat{\mathbf{d}}_m + b_m\mathbf{1} - \hat{\mathbf{y}}_m)\right) \tag{19.14}$$

Trong mục tiếp theo, chúng ta sẽ giải quyết bài toán này trên Python.

## 19.3 Lập trình trên Python {#lap-trinh-python}

Trước hết, chúng ta sẽ viết một `class` `MF` thực hiện việc tối ưu các biến với một ma trận utility được cho dưới dạng `Y_data` giống như với NBCF.

Trước tiên, ta khai báo một vài thư viện cần thiết và khởi tạo `class` `MF`

```python
from __future__ import print_function
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse

class MF(object):
    def __init__(self, Y, K, lam = 0.1, Xinit = None, Winit = None,
         learning_rate = 0.5, max_iter = 1000, print_every = 100):
        self.Y      = Y    # represents the utility matrix
        self.K      = K    #
        self.lam    = lam  # regularization parameter
        self.learning_rate = learning_rate # for gradient descent
        self.max_iter = max_iter # maximum number of iterations
        self.print_every = print_every # print loss after each a few iters
        self.n_users = int(np.max(Y[:, 0])) + 1
        self.n_items = int(np.max(Y[:, 1])) + 1
        self.n_ratings = Y.shape[0] # number of known ratings
        self.X = np.random.randn(self.n_items, K) if Xinit is None else Xinit
        self.W = np.random.randn(K, self.n_users) if Winit is None else Winit
        self.b = np.random.randn(self.n_items) # item biases
        self.d = np.random.randn(self.n_users) # user biases
```

Tiếp theo, chúng ta viết các phương thức `loss`, `updateXb`, `updateWd` cho `class` `MF`.

```python
    def loss(self):
        L = 0
        for i in range(self.n_ratings):
            # user_id, item_id, rating
            n, m, rating = int(self.Y[i, 0]), int(self.Y[i, 1]), self.Y[i, 2]
            L += 0.5*(self.X[m].dot(self.W[:, n]) + self.b[m] + self.d[n] - rating)**2

        L /= self.n_ratings
        # regularization, don't ever forget this
        return L + 0.5*self.lam*(np.sum(self.X**2) + np.sum(self.W**2))
    def updateXb(self):
        for m in range(self.n_items):
            # get all users who rated item m and get the corresponding ratings
            ids = np.where(self.Y[:, 1] == m)[0] # row indices of items m
            user_ids, ratings = self.Y[ids, 0].astype(np.int32), self.Y[ids, 2]
            Wm, dm = self.W[:, user_ids], self.d[user_ids]
            for i in range(30): # 30 iteration for each sub problem
                xm = self.X[m]
                error = xm.dot(Wm) + self.b[m] + dm - ratings
                grad_xm = error.dot(Wm.T)/self.n_ratings + self.lam*xm
                grad_bm = np.sum(error)/self.n_ratings
                # gradient descent
                self.X[m] -= self.learning_rate*grad_xm.reshape(-1)
                self.b[m] -= self.learning_rate*grad_bm
    def updateWd(self): # and d
        for n in range(self.n_users):
            # get all items rated by user n, and the corresponding ratings
            ids = np.where(self.Y[:,0] == n)[0] # row indices of items rated by user n
            item_ids, ratings = self.Y[ids, 1].astype(np.int32), self.Y[ids, 2]
            Xn, bn = self.X[item_ids], self.b[item_ids]
            for i in range(30): # 30 iteration for each sub problem
                wn = self.W[:, n]
                error = Xn.dot(wn) + bn + self.d[n] - ratings
                grad_wn = Xn.T.dot(error)/self.n_ratings + self.lam*wn
                grad_dn = np.sum(error)/self.n_ratings
                # gradient descent
                self.W[:, n] -= self.learning_rate*grad_wn.reshape(-1)
                self.d[n] -= self.learning_rate*grad_dn
```

Phần tiếp theo là quá trình tối ưu chính của MF (`fit`), dự đoán *rating* mới (`pred`) và đánh giá chất lượng mô hình bằng root-mean-square error (`evaluate_RMSE`).

```python
    def fit(self):
        for it in range(self.max_iter):
            self.updateWd()
            self.updateXb()
            if (it + 1) % self.print_every == 0:
                rmse_train = self.evaluate_RMSE(self.Y)
                print('iter = %d, loss = %.4f, RMSE train = %.4f'%(it + 1,
                self.loss(), rmse_train))
```

```python
    def pred(self, u, i):
        """
        predict the rating of user u for item i
        """
        u, i = int(u), int(i)
        pred = self.X[i, :].dot(self.W[:, u]) + self.b[i] + self.d[u]# + bias
        return max(0, min(5, pred)) # pred should be between 0 and 5 in MoviesLen
    def evaluate_RMSE(self, rate_test):
        n_tests = rate_test.shape[0] # number of test
        SE = 0 # squared error
        for n in range(n_tests):
            pred = self.pred(rate_test[n, 0], rate_test[n, 1])
            SE += (pred - rate_test[n, 2])**2
        RMSE = np.sqrt(SE/n_tests)
        return RMSE
```

Tới đây, chúng ta đã xây dựng trong `class` `MF` với các phương thức cần thiết. Tiếp theo, chúng ta kiểm tra chất lượng mô hình khi nó được áp dụng lên tập dữ liệu MovieLens 100k.

```python
r_cols = ['user_id', 'movie_id', 'rating', 'unix_timestamp']
ratings_base = pd.read_csv('ml-100k/ua.base', sep='\t', names=r_cols)
ratings_test = pd.read_csv('ml-100k/ua.test', sep='\t', names=r_cols)

rate_train = ratings_base.as_matrix()
rate_test = ratings_test.as_matrix()

# indices start from 0
rate_train[:, :2] -= 1
rate_test[:, :2] -= 1

rs = MF(rate_train, K = 50, lam = .01, print_every = 5, learning_rate = 50,
   max_iter = 30)
rs.fit()
# evaluate on test data
RMSE = rs.evaluate_RMSE(rate_test)
print('\nMatrix Factorization CF, RMSE = %.4f' %RMSE)
```

*Kết quả:*

```text
iter = 5, loss = 0.4447, RMSE train = 0.9429
iter = 10, loss = 0.4215, RMSE train = 0.9180
iter = 15, loss = 0.4174, RMSE train = 0.9135
iter = 20, loss = 0.4161, RMSE train = 0.9120
iter = 25, loss = 0.4155, RMSE train = 0.9114
iter = 30, loss = 0.4151, RMSE train = 0.9111

Matrix Factorization CF, RMSE = 0.9621
```

RMSE thu được là 0.9621, tốt hơn so với NBCF trong chương trước (0.9688).

## 19.4 Thảo luận {#thao-luan}

- **Nonnegative matrix factorization.** Khi dữ liệu chưa được chuẩn hoá, chúng đều mang các giá trị không âm. Kể cả trong trường hợp dải giá trị của *rating* có chứa giá trị âm, ta chỉ cần cộng thêm vào ma trận utility một giá trị hợp lý để có được các *rating* là các số không âm. Khi đó, một phương pháp matrix factorization khác với thêm ràng buộc cũng được sử dụng rất nhiều và mang lại hiệu quả cao trong recommendation system là *nonnegative matrix factorization* (NMF) [ZWFM06], tức phân tích ma trận thành tích các ma trận có các phần tử không âm.

Thông qua matrix factorization, các *user* và *item* được liên kết với nhau bởi các *đặc trưng ẩn*. Độ liên kết của mỗi *user* và *item* tới mỗi đặc trưng ẩn được đo bằng thành phần tương ứng trong vector đặc trưng của chúng, giá trị càng lớn thể hiện việc *user* hoặc *item* có liên quan đến đặc trưng ẩn đó càng lớn. Bằng trực giác, sự liên quan của một *user* hoặc *item* đến một đặc trưng ẩn nên là một số không âm với giá trị 0 thể hiện việc *không liên quan*. Hơn nữa, mỗi *user* và *item* chỉ liên quan đến một vài đặc trưng ẩn nhất định. Vì vậy, các vector đặc trưng cho *user* và *item* nên là các vector không âm và có rất nhiều giá trị bằng 0. Những nghiệm này có thể đạt được bằng cách cho thêm ràng buộc không âm vào các thành phần của $\mathbf{X}$ và $\mathbf{W}$. Đây chính là nguồn gốc của ý tưởng và tên gọi *nonnegative matrix factorization*.

- **Incremental matrix factorization.** Như đã đề cập, thời gian dự đoán của một *recommendation system* sử dụng matrix factorization là rất nhanh nhưng thời gian huấn luyện là khá lâu với các tập dữ liệu lớn. Thực tế cho thấy, ma trận utility thay đổi liên tục vì có thêm *user*, *item* cũng như các *rating* mới hoặc *user* muốn thay đổi *rating* của họ, vì vậy các tham số mô hình cũng phải thường xuyên được cập nhật. Điều này đồng nghĩa với việc ta phải tiếp tục thực hiện quá trình *training* vốn tốn khá nhiều thời gian. Việc này được giải quyết phần nào bằng *incremental matrix factorization* [VJG14]. *Từ incremental có thể được hiểu là điều chỉnh nhỏ cho phù hợp với dữ liệu.*
- Bài toán tối ưu của matrix factorization có nhiều hướng giải quyết khác ngoài cách áp dụng *gradient descent*. Bạn đọc có thể xem thêm *Alternating Least Squares* (ALS) (<https://goo.gl/g2M4fb>), *Generalized Low Rank Models* (<https://goo.gl/DrDWyW>), và *Singular Value Decomposition* [SKKR02, Pat07]. Chương 20 sẽ bàn kỹ hơn về *Singular Value Decomposition*.
- Source code trong chương này có thể được tìm thấy tại <https://goo.gl/XbbFH4>.

[^1]: việc chuẩn hoá sẽ được tự động thực hiện thông qua việc huấn luyện $\mathbf{b}$ và $\mathbf{d}$.
[^2]: Bạn đọc có thể thử cộng thêm $\lVert\mathbf{b}\rVert_2^2 + \lVert\mathbf{d}\rVert_2^2$ vào trong dấu ngoặc của regularization loss. Kết quả có thể thay đổi, nhưng không đáng kể.
