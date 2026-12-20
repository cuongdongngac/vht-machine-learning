---
title: "Chương 8: Overfitting"
description: "Chương 8: Overfitting — underfitting, training/test error, validation, cross-validation, regularization, early stopping."
---

# Chương 8: Overfitting

Overfitting là một hiện tượng *không mong muốn* thường gặp, người *xây dựng* mô hình machine learning cần *nắm được* các *kỹ thuật* để *tránh* hiện tượng này.

## 8.1 Giới thiệu {#gioi-thieu}

Trong các bài toán supervised learning, chúng ta thường phải *đi tìm* một mô hình *ánh xạ* các vector đặc trưng thành các kết quả *tương ứng* trong training set. Tức là *đi tìm* hàm số $f$ sao cho $y_i \approx f(\mathbf{x}_i), \forall i = 1, 2, \dots, N$. Một cách *tự nhiên*, ta sẽ *đi tìm* các tham số mô hình của $f$ sao cho việc *xấp xỉ* có *sai số* *càng nhỏ càng tốt*. Nói cách khác, mô hình càng *khớp* (*fit*) với dữ liệu càng tốt. Tuy nhiên, *sự thật* là nếu một mô hình *quá fit* với dữ liệu thì nó sẽ gây *phản tác dụng*. Hiện tượng *quá fit* này trong machine learning được gọi là *overfitting*. Đây là một hiện tượng *xấu* cần *tránh*. Vì có thể mô hình rất *fit* với training set nhưng lại không *biểu diễn* tốt dữ liệu không được *nhìn thấy* khi *huấn luyện*. Một mô hình chỉ *mô tả* tốt training set là mô hình không có *tính tổng quát* (*generalization*). Một mô hình *tốt* là mô hình có *tính tổng quát*.

Để có *cái nhìn đầu tiên* về overfitting, chúng ta cùng xem <FigRef figs="8.1">Hình 8.1</FigRef>. Có 50 điểm dữ liệu, ở đó *đầu ra* bằng một *đa thức bậc ba* của *đầu vào* cộng thêm *nhiễu*. Tập dữ liệu này được *chia* làm *hai phần*: 30 điểm dữ liệu *màu đỏ* là training set, 20 điểm dữ liệu *màu vàng* là dữ liệu *kiểm thử*. *Đồ thị* của đa thức bậc ba này được *cho bởi* đường *nét đứt* *màu xanh lục*. Bài toán *đặt ra* là *giả sử* ta không *biết* mô hình *ban đầu* mà chỉ *biết* các điểm dữ liệu, hãy *tìm* một mô hình tốt để *mô tả* *quan hệ* giữa đầu vào và đầu ra của dữ liệu đã cho. *Giả sử* *biết thêm* rằng mô hình được *mô tả* bởi một đa thức.

*Nhắc lại* đa thức *nội suy* Lagrange. Cho $N$ cặp điểm dữ liệu $(x_1, y_1), (x_2, y_2), \dots, (x_N, y_N)$ với các $x_i$ khác nhau *đôi một*, luôn *tìm được* một đa thức $P(.)$ bậc *không vượt quá* $N - 1$ sao cho $P(x_i) = y_i, \forall i = 1, 2, \dots, N$.

<figure id="fig-8-1" data-figs="8.1 8.1A 8.1B 8.1C 8.1D">
  <img src="/figures/ch08/fig-8-1.jpg" alt="Hình 8.1 Underfitting và overfitting với polynomial regression">
  <figcaption><strong>Hình 8.1:</strong> Underfitting và overfitting với polynomial regression.</figcaption>
</figure>

Như đã *đề cập* trong Chương 7, với *loại* dữ liệu này, chúng ta có thể *áp dụng* polynomial regression với vector đặc trưng là $\mathbf{x} = [1, x, x^2, x^3, \dots, x^d]^T$ cho đa thức bậc $d$. *Điều quan trọng* là cần *xác định* bậc $d$ của đa thức.

*Rõ ràng* là một đa thức bậc *không vượt quá* 29 có thể *fit* được *hoàn toàn* với 30 điểm trong tập training set. *Xét* một vài *giá trị* $d = 2, 4, 8, 16$. Với $d = 2$, mô hình không *thực sự* tốt vì *mô hình dự đoán* (*predicted model*) *quá khác* so với *mô hình thực* (*true model*); *thậm chí* nó có *xu hướng* *đi xuống* khi mà dữ liệu đang có *hướng đi lên*. Trong *trường hợp* này, ta nói mô hình bị *underfitting*. Với $d = 8$, với các điểm dữ liệu trong training set, mô hình *dự đoán* và mô hình *thực* là *khá giống nhau*. Tuy nhiên, về *phía phải*, đa thức bậc 8 cho *kết quả* *hoàn toàn ngược* với *xu hướng* của dữ liệu. *Điều tương tự* *xảy ra* trong trường hợp $d = 16$. Đa thức bậc 16 này *quá fit* training set. Việc *quá fit* trong trường hợp bậc 16 là *không tốt* vì mô hình có thể đang *cố gắng* *mô tả* *nhiễu* hơn là dữ liệu. Hiện tượng *xảy ra* ở hai trường hợp đa thức *bậc cao* này được gọi là *overfitting*. *Độ phức tạp* của đồ thị trong hai trường hợp này cũng *khá lớn*, *dẫn đến* các đường *dự đoán* không được *tự nhiên*.

Với $d = 4$, mô hình *dự đoán* *khá giống* với mô hình *thực*. *Hệ số* *bậc cao nhất* *tìm được* rất gần với 0[^1], vì vậy đa thức *bậc bốn* này *khá gần* với đa thức bậc ba *ban đầu*. *Đây* *chính là* một mô hình *tốt*.

Overfitting là *hiện tượng* mô hình *tìm được* *quá khớp* với dữ liệu huấn luyện. *Việc này* sẽ *gây ra* *hậu quả* lớn nếu trong training set có nhiễu. Khi đó, mô hình quá *chú trọng* vào việc *xấp xỉ* training set mà *quên đi* việc *quan trọng hơn* là *tính tổng quát*, *khiến cho* mô hình không *thực sự* *mô tả* tốt dữ liệu *ngoài* training set. Overfitting *đặc biệt* *xảy ra* khi *lượng* dữ liệu huấn luyện *quá nhỏ* hoặc *độ phức tạp* của mô hình *quá cao*. Trong ví dụ *trên đây*, *độ phức tạp* của mô hình có thể được *coi là* bậc của đa thức cần tìm.

Vậy, có *những* *kỹ thuật* nào *giúp* *tránh* overfitting?

*Trước hết*, chúng ta cần một vài *đại lượng* để *đánh giá* *chất lượng* của mô hình trên training set và test set. *Dưới đây* là hai *đại lượng* *đơn giản*, với *giả sử* $\mathbf{y}$ là đầu ra *thực sự* (có thể là vector), và $\hat{\mathbf{y}}$ là đầu ra *dự đoán* bởi mô hình.

**Training error:** *Đại lượng* này là *mức độ sai khác* giữa đầu ra *thực* và đầu ra *dự đoán* của mô hình, thường là *giá trị* của hàm mất mát *áp dụng* lên training data. Hàm mất mát này cần có một *thừa số* $\frac{1}{N_{\text{train}}}$ để *tính* giá trị *trung bình*, tức *mất mát* *trung bình* trên mỗi điểm dữ liệu. Với các bài toán regression, đại lượng này thường được *xác định* bởi *mean squared error (MSE)*.

$$\text{training error} = \frac{1}{2N_{\text{train}}} \sum_{\text{training set}} \lVert \mathbf{y} - \hat{\mathbf{y}} \rVert_2^2$$

Với classification, *trung bình cộng* của *cross entropy loss* (với *softmax regression*) hoặc *hinge loss* (với *multi-class SVM*) thường được *sử dụng*.

**Test error:** *Tương tự* như trên, nhưng mô hình *tìm được* được *áp dụng* vào test data. *Chú ý* rằng, khi *xây dựng* mô hình, ta không được *sử dụng* thông tin trong tập dữ liệu này. Với regression, đại lượng này thường được *định nghĩa* bởi

$$\text{test error} = \frac{1}{2N_{\text{test}}} \sum_{\text{test set}} \lVert \mathbf{y} - \hat{\mathbf{y}} \rVert_2^2$$

*Việc lấy trung bình là quan trọng vì lượng dữ liệu trong tập huấn luyện và tập kiểm thử có thể chênh lệch rất nhiều.*

Một mô hình được *coi là* *tốt* (*fit*) nếu cả *training error* và *test error* đều *thấp*. *Nếu* *training error* *thấp* nhưng *test error* *cao*, ta nói mô hình bị *overfitting*. *Nếu* *training error* *cao* và *test error* *cao*, ta nói mô hình bị *underfitting*. *Xác suất* để *xảy ra* việc *training error* cao nhưng *test error* thấp là *rất nhỏ*. Trong chương này, chúng ta sẽ *làm quen* với hai *kỹ thuật* *phổ biến* *giúp* *tránh* overfitting là *validation* và *regularization*.

## 8.2 Validation {#validation}

### 8.2.1 Validation

Một mô hình là *tốt* nếu cả training error và test error đều *nhỏ*. Tuy nhiên, khi *xây dựng* một mô hình *chỉ* dựa trên training set, *làm thế nào* để *biết được* *chất lượng* của nó trên test set?

*Phương pháp* *đơn giản nhất* là *trích* từ training set ra một *tập con* nhỏ và *thực hiện* việc *đánh giá* mô hình trên tập con nhỏ này. *Tập con* nhỏ được *trích ra* từ training set này được gọi là *validation set*. Lúc này, **training set mới là phần còn lại của training set ban đầu**. *Việc này* khá *giống* với việc chúng ta *ôn thi*. *Giả sử* các *đề thi* của các *năm trước* là training set, *đề thi* năm nay là test set mà ta *chưa biết*. Khi *ôn tập*, ta thường *chia* đề các năm trước ra hai phần: *phần* thứ nhất có thể *xem* *lời giải* và *tài liệu* để *ôn tập*, *phần* còn lại ta *tự làm* mà không *sử dụng* *tài liệu* để *tự đánh giá* *kiến thức* của mình. Lúc này, *phần* thứ nhất *đóng vai trò* là training set mới, *trong khi* *phần* thứ hai *chính là* validation set. *Nếu* *kết quả* *bài làm* trên phần thứ hai là *khả quan*, ta có thể *tự tin* hơn khi vào *bài thi thật*.

Lúc này, có *ba* *đại lượng* cần được *quan tâm*: *training error* trên training set mới, *validation error* được *định nghĩa* *tương tự* trên validation set, và *test error* trên test set. Với *khái niệm* mới này, ta *tìm* mô hình sao cho cả *training error* và *validation error* đều *nhỏ*, qua đó có thể *dự đoán* được rằng *test error* cũng nhỏ. Để *làm được* việc này, ta có thể *huấn luyện* nhiều mô hình *khác nhau* *dựa trên* training set, sau đó *áp dụng* các mô hình *tìm được* và *tính* *validation error*. Mô hình *cho* *validation error* *nhỏ nhất* sẽ là một mô hình *tốt*.

Thông thường, ta *bắt đầu* từ mô hình *đơn giản*, sau đó *tăng dần* *độ phức tạp* của mô hình. Khi độ phức tạp này *tăng lên*, training error sẽ có *xu hướng* *nhỏ dần*, nhưng *điều tương tự* có thể không *xảy ra* ở validation error. Validation error *ban đầu* thường *giảm dần* và đến *một lúc* sẽ *tăng lên* do overfitting *xảy ra* trên training khi độ phức tạp của mô hình *tăng lên*. Để *chọn ra* một mô hình *tốt*, ta *quan sát* validation error. Khi *validation error* có *chiều hướng* *tăng lên* thì ta *chọn* mô hình *trước đó*.

<FigRef figs="8.2">Hình 8.2</FigRef> *mô tả* ví dụ *phía trên* với bậc của đa thức *tăng* *từ một đến tám*. Validation set là 10 điểm được *lấy ra* *ngẫu nhiên* từ training set 30 điểm *ban đầu*. Chúng ta hãy tạm chỉ xét hai *đường* *màu lam* và *đỏ*, *tương ứng với* training error và validation error. Khi bậc của đa thức *tăng lên*, training error có *xu hướng* *giảm*. *Điều này* *dễ hiểu* vì đa thức bậc *càng cao*, việc *xấp xỉ* càng *chính xác*. *Quan sát* đường màu đỏ, khi bậc của đa thức là ba hoặc bốn thì validation error *thấp*, sau đó nó *tăng dần lên*. *Dựa vào* validation error, ta có thể *xác định* được bậc *cần chọn* là ba hoặc bốn. *Quan sát tiếp* đường *màu lục*, *tương ứng với* test error, thật là *trùng hợp*, với bậc *bằng* ba hoặc bốn, test error cũng *đạt* giá trị *nhỏ nhất*, sau đó *tăng dần lên*. Vậy *cách làm* này ở đây đã *tỏ ra* *hiệu quả*. Và mô hình *phù hợp* là mô hình có bậc *bằng* ba hoặc bốn. Trong ví dụ này, validation set *đóng vai trò* *tìm ra* bậc của đa thức, training set *đóng vai trò* trong việc *tìm* các *hệ số* của đa thức với bậc *đã biết*. Các *hệ số* của đa thức *chính là* các *model parameter*, trong khi bậc của đa thức có thể được *coi là* *hyperparameter*. *Cả* training set và validation set đều *đóng vai trò* *xây dựng* mô hình. *Nhắc lại* rằng hai *tập hợp* này được *tách ra* từ training set *ban đầu*.

<figure id="fig-8-2">
  <img src="/figures/ch08/fig-8-2.jpg" alt="Hình 8.2 Lựa chọn mô hình dựa trên validation error">
  <figcaption><strong>Hình 8.2:</strong> Lựa chọn mô hình dựa trên validation error.</figcaption>
</figure>

Việc không *sử dụng* test data khi *lựa chọn* mô hình ở trên nhưng vẫn có được *kết quả* *khả quan* vì ta đã *giả sử* rằng validation data và test data có *chung* một *đặc điểm* nào đó (*chung* *phân phối* và đều chưa được mô hình *nhìn thấy* khi *huấn luyện*). Và khi cả hai đều là chưa được *nhìn thấy*, error trên hai tập này sẽ *tương đối* *giống nhau*.

*Để ý* rằng, khi bậc *nhỏ* (*bằng* một hoặc hai), cả *ba* error đều *cao*, khi đó *underfitting* *xảy ra*.

### 8.2.2 Cross-validation

Trong nhiều *trường hợp*, chúng ta có rất *hạn chế* *số lượng* dữ liệu để *xây dựng* mô hình. *Nếu* *lấy* *quá nhiều* dữ liệu trong training set ra *làm* dữ liệu validation, phần dữ liệu *còn lại* của training set là *không đủ* để *xây dựng* mô hình. Lúc này, validation set phải *thật nhỏ* để *giữ được* *lượng* dữ liệu cho training *đủ lớn*. Tuy nhiên, một *vấn đề* khác *nảy sinh*. Khi validation set *quá nhỏ*, *hiện tượng* overfitting lại có thể *xảy ra* với training set *còn lại*. Có *giải pháp* nào cho *tình huống* này không?

*Câu trả lời* là *cross-validation*.

*Cross-validation* là một *cải tiến* của validation với *lượng* dữ liệu trong validation set là *nhỏ* nhưng *chất lượng* mô hình được *đánh giá* trên *nhiều* tập validation *khác nhau*. *Một cách* thường được *sử dụng* là *chia* training set ra $k$ tập con không *giao nhau*, có *kích thước* *gần bằng nhau*. Tại *mỗi lần*, được gọi là một *run*, một trong số $k$ tập con được *lấy ra* *làm* validation set. *Nhiều* mô hình *khác nhau* sẽ được *xây dựng* *dựa vào* *hợp* của $k - 1$ tập con *còn lại*. Mô hình *cuối* được *xác định* *dựa trên* *trung bình* của các training error và validation error. *Cách làm* này còn có *tên gọi* là **k-fold cross-validation**.

Khi $k$ *bằng với* *số lượng* phần tử trong training set ban đầu, *tức* mỗi tập con có *đúng* một phần tử, ta *gọi* *kỹ thuật* này là **leave-one-out**.

*Thư viện* scikit-learn *hỗ trợ* rất nhiều *phương thức* cho *phân chia* dữ liệu và *tính toán* error của các mô hình. *Bạn đọc* có thể *xem thêm* *Cross-validation: evaluating estimator performance* (<https://goo.gl/Ars2cr>).

## 8.3 Regularization {#regularization}

Một *nhược điểm* lớn của cross-validation là *số lượng* mô hình cần *huấn luyện* *tỉ lệ thuận* với $k$. *Điều đáng nói* là mô hình polynomial regression như trên *chỉ* có một tham số *liên quan* đến độ phức tạp của mô hình cần *xác định* là bậc của đa thức. Trong nhiều bài toán, *lượng* tham số cần *xác định* thường *lớn hơn nhiều*, và *khoảng giá trị* của mỗi tham số cũng *rộng hơn nhiều*, *chưa kể đến* việc có những tham số có thể là *số thực*. *Điều này* *dẫn đến* việc *huấn luyện* nhiều mô hình là *khó khả thi*. Có một *kỹ thuật* *giúp* số mô hình cần *huấn luyện* *giảm đi nhiều*, *thậm chí* chỉ một mô hình. *Kỹ thuật* này có *tên gọi* là *regularization*.

*Regularization, một cách dễ hiểu, là thay đổi mô hình một chút, chấp nhận hy sinh độ chính xác trong training set, nhưng giảm độ phức tạp của mô hình, giúp tránh overfitting trong khi vẫn giữ được tính tổng quát của nó.*

*Dưới đây* là một vài *kỹ thuật* regularization.

### 8.3.1 Early stopping

*Rất nhiều* các mô hình machine learning được *xây dựng* bằng cách *sử dụng* các thuật toán *lặp* cho tới khi hàm mất mát *hội tụ* để *tìm ra* *nghiệm*. Nhìn chung, *giá trị* hàm mất mát *giảm dần* khi số *vòng lặp* *tăng lên*. Một *giải pháp* *giúp* *giảm* overfitting là *dừng* thuật toán trước khi nó *hội tụ*. *Giải pháp* này có *tên là* *early stopping*.

Vậy *dừng* khi nào là *phù hợp*? Một *kỹ thuật* thường được *sử dụng* là *tách* từ training set ra một validation set như trên. *Trong khi* *huấn luyện*, ta *tính toán* cả training error và validation error, nếu training error vẫn có *xu hướng* *giảm* nhưng validation error có xu hướng *tăng lên* thì ta *dừng* thuật toán.

<FigRef figs="8.3">Hình 8.3</FigRef> *mô tả* cách tìm *điểm* *stopping*. Chúng ta *thấy* rằng phương pháp này *khá giống* với phương pháp *tìm* bậc của đa thức ở *phần trên* của *bài viết*, với độ phức tạp của mô hình có thể được *coi là* số vòng lặp *cần chạy*. Số vòng lặp *càng cao* thì hàm mất mát *càng nhỏ*, *tức* mô hình có *khả năng* *quá fit* với training set.

<figure id="fig-8-3">
  <img src="/figures/ch08/fig-8-3.jpg" alt="Hình 8.3 Early stopping">
  <figcaption><strong>Hình 8.3:</strong> Early stopping. Đường màu xanh là training error, màu đỏ là validation error. Trục <em>x</em> thể hiện số lượng vòng lặp, trục <em>y</em> là giá trị error. Thuật toán huấn luyện dừng lại tại vòng lặp mà validation error đạt giá trị nhỏ nhất (Nguồn: Overfitting – Wikipedia).</figcaption>
</figure>

### 8.3.2 Thêm số hạng vào hàm mất mát

*Kỹ thuật* regularization *phổ biến hơn* là *thêm vào* hàm mất mát một *số hạng* nữa. *Số hạng* này thường *dùng* để *đánh giá* *độ phức tạp* của mô hình với giá trị *lớn* *thể hiện* mô hình *phức tạp*. Hàm mất mát *mới* này được gọi là **regularized loss function**, thường được *định nghĩa* như sau:

$$\mathcal{L}_{\text{reg}}(\theta) = \mathcal{L}(\theta) + \lambda R(\theta)$$

*Nhắc lại* rằng $\theta$ được *dùng* để *ký hiệu* các tham số trong mô hình. $\mathcal{L}(\theta)$ là hàm mất mát *phụ thuộc* vào training set và $\theta$, $R(\theta)$ là *số hạng* regularization *chỉ* *phụ thuộc* vào $\theta$. *Số vô hướng* $\lambda$ thường là một số *dương* *nhỏ*, còn được gọi là *tham số regularization* (*regularization parameter*). Tham số regularization thường được *chọn* là các giá trị *nhỏ* để *đảm bảo* *nghiệm* của bài toán tối ưu $\mathcal{L}_{\text{reg}}(\theta)$ không *quá xa* *nghiệm* của bài toán tối ưu $\mathcal{L}(\theta)$.

*Hai* hàm regularization *phổ biến* là $\ell_1$ *norm* và $\ell_2$ *norm regularization* (*viết gọn* là $\ell_1$ *regularization* và $\ell_2$ *regularization*). Ví dụ, khi *chọn* $R(\mathbf{w}) = \lVert\mathbf{w}\rVert_2^2$ cho hàm mất mát của linear regression, chúng ta sẽ *đạt được* *ridge regression*. Hàm regularization này *khiến* các *hệ số* trong $\mathbf{w}$ không *quá lớn*, *giúp* *tránh* việc đầu ra *phụ thuộc* *quá nhiều* vào một đặc trưng nào đó. Trong khi đó, khi *chọn* $R(\mathbf{w}) = \lVert\mathbf{w}\rVert_1$, *nghiệm* $\mathbf{w}$ *tìm được* có *xu hướng* *rất nhiều* phần tử *bằng không* (*sparse solution*[^2]). Khi *thêm* $\ell_1$ *regularization* vào hàm mất mát của linear regression, chúng ta sẽ *thu được* LASSO regression. Các *thành phần* *khác không* của $\mathbf{w}$ *tương đương* với các đặc trưng *quan trọng* *đóng góp* vào việc *dự đoán* đầu ra. Các đặc trưng *ứng với* thành phần *bằng không* của $\mathbf{w}$ được *coi là* *ít quan trọng*. Chính vì vậy, LASSO regression cũng được *coi là* một phương pháp *giúp* *lựa chọn* những đặc trưng *hữu ích* cho mô hình; nó cũng là một trong các phương pháp *feature selection*.

$\ell_1$ *regularization* *được cho là* *giúp* cho mô hình *robust* (*ít* bị *ảnh hưởng* bởi *nhiễu*) hơn *so với* $\ell_2$ *regularization*. Tuy nhiên, *hạn chế* của $\ell_1$ *regularization* là *đạo hàm* của $\ell_1$ *norm* không *xác định* tại không (*đạo hàm* của hàm *trị tuyệt đối*), *dẫn đến* việc *tìm nghiệm* thường *tốn thời gian* hơn. Trong khi đó, *đạo hàm* của $\ell_2$ *norm* *xác định* *mọi nơi*, và trong nhiều *trường hợp*, ta có thể *tìm được* *công thức nghiệm* cho phương trình *đạo hàm* của (*regularized*) *loss function* *bằng không*. Các nghiệm có *công thức* *xác định* được gọi là *closed-form solution*.

Trong neural network, việc *sử dụng* $\ell_2$ *regularization* còn được gọi là *weight decay* [KH92]. Ngoài ra, *gần đây* một phương pháp regularization rất *hiệu quả* cho neural network được *sử dụng* là *dropout* [SHK+14].

## 8.4 Đọc thêm {#doc-them}

1. A. Krogh *et al.*, *A simple weight decay can improve generalization*. NIPS 1991 [KH92].

2. N. Srivastava *et al.*, *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, Journal of Machine Learning Research 15.1 (2014): 1929-1958 [SHK+14].

3. *Understanding the Bias-Variance Tradeoff* (<https://goo.gl/yvQv3w>).

[^1]: Source code tại <https://goo.gl/uD9hm1>.

[^2]: *L1 Norm Regularization and Sparsity Explained for Dummies* (<https://goo.gl/VqPTLh>).
