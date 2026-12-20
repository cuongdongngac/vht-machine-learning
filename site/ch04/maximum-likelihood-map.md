---
title: "Chương 4: Maximum Likelihood và Maximum A Posteriori"
description: "Chương 4: Maximum Likelihood và Maximum A Posteriori — ước lượng tham số theo MLE và MAP, conjugate prior, hyperparameter và tránh overfitting."
---

# Chương 4: Maximum Likelihood và Maximum A Posteriori

## 4.1 Giới thiệu {#gioi-thieu}

Có rất nhiều mô hình machine learning được xây dựng dựa trên các mô hình thống kê (*statistical models*). Các mô hình thống kê thường dựa trên các phân phối xác suất đã được đề cập trong Chương 3. Với phân phối Bernoulli, tham số là biến $\lambda$. Với phân phối chuẩn nhiều chiều, các tham số là mean vector $\boldsymbol{\mu}$ và ma trận hiệp phương sai $\boldsymbol{\Sigma}$. Với một mô hình thống kê bất kỳ, ký hiệu $\theta$ là tập hợp tất cả các tham số của mô hình đó. Learning chính là quá trình *ước lượng* (*estimate*) bộ tham số $\theta$ sao cho mô hình tìm được khớp với phân phối của dữ liệu nhất. Quá trình này còn được gọi là *ước lượng tham số* (*parameter estimation*).

Có hai cách ước lượng tham số thường được dùng trong các mô hình machine learning thống kê. Cách thứ nhất chỉ dựa trên dữ liệu đã biết trong tập huấn luyện, được gọi là *maximum likelihood estimation hay ML estimation hoặc MLE*. Cách thứ hai không những dựa trên tập huấn luyện mà còn dựa trên những thông tin biết trước của các tham số. Những thông tin này có thể có được bằng *cảm quan* của người xây dựng mô hình. *Cảm quan* càng rõ ràng, càng hợp lý thì khả năng thu được bộ tham số tốt là càng cao. Chẳng hạn, thông tin biết trước của $\lambda$ trong Bernoulli distribution là việc nó là một số trong đoạn $[0, 1]$. Với bài toán tung đồng xu, với $\lambda$ là xác suất có được mặt *head*, ta dự đoán được rằng giá trị này nên là một số gần với 0.5. Cách ước lượng tham số thứ hai này được gọi là *maximum a posteriori estimation hay MAP estimation*. Trong chương này, chúng ta cùng tìm hiểu ý tưởng và cách giải quyết bài toán ước lượng tham số mô hình theo MLE hoặc MAP Estimation.

## 4.2 Maximum likelihood estimation {#maximum-likelihood-estimation}

### 4.2.1 Ý tưởng

Giả sử có các điểm dữ liệu $\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_N$. Giả sử thêm rằng ta đã biết các điểm dữ liệu này tuân theo một phân phối nào đó được mô tả bởi bộ tham số $\theta$.

Maximum likelihood estimation là việc đi tìm bộ tham số $\theta$ sao cho xác suất sau đây đạt giá trị lớn nhất:

$$\theta = \argmax_{\theta} p(\mathbf{x}_1, \dots, \mathbf{x}_N \mid \theta) \tag{4.1}$$

Biểu thức (4.1) có ý nghĩa như thế nào và vì sao việc này có lý?

Giả sử rằng ta đã biết dạng của mô hình, và mô hình này được mô tả bởi bộ tham số $\theta$. Như vậy, $p(\mathbf{x}_1 \mid \theta)$ chính là xác suất xảy ra sự kiện $\mathbf{x}_1$ biết rằng mô hình được mô tả bởi bộ tham số $\theta$ (đây là một xác suất có điều kiện). Và $p(\mathbf{x}_1, \dots, \mathbf{x}_N \mid \theta)$ chính là xác suất để toàn bộ các sự kiện $\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_N$ đồng thời xảy ra, xác suất đồng thời này còn được gọi là likelihood. Ở đây, likelihood chính là hàm mục tiêu.

Bởi vì sự việc đã xảy ra, tức dữ liệu huấn luyện bản thân chúng đã như thế, xác suất đồng thời này cần phải càng cao càng tốt. Việc này cũng giống như việc đã biết kết quả, và ta cần đi tìm *nguyên nhân* sao cho xác suất xảy ra kết quả càng cao càng tốt. MLE chính là việc đi tìm bộ tham số $\theta$ sao cho Likelihood là lớn nhất. Trong mô hình này ta cũng có một bài toán tối ưu với hàm mục tiêu là $p(\mathbf{x}_1, \dots, \mathbf{x}_N \mid \theta)$. Lúc này ta không tối thiểu hàm mục tiêu mà cần tối đa nó, vì ta muốn rằng xác suất xảy ra việc này là lớn nhất.

### 4.2.2 Giả sử về sự độc lập và log-likelihood

Việc giải trực tiếp bài toán (4.1) thường là phức tạp vì việc đi tìm mô hình xác suất đồng thời cho toàn bộ dữ liệu là ít khi khả thi. Một cách tiếp cận phổ biến là giả sử đơn giản rằng các điểm dữ liệu $\mathbf{x}_n$ là độc lập với nhau. Nói cách khác, ta xấp xỉ likelihood trong (4.1) bởi

$$p(\mathbf{x}_1, \dots, \mathbf{x}_N \mid \theta) \approx \prod_{n=1}^N p(\mathbf{x}_n \mid \theta) \tag{4.2}$$

(Nhắc lại rằng hai sự kiện $x, y$ là độc lập nếu xác suất đồng thời của chúng bằng tích xác suất của từng sự kiện: $p(x, y) = p(x)p(y)$. Và khi là xác suất có điều kiện: $p(x, y \mid z) = p(x \mid z)p(y \mid z)$.)

Lúc đó, bài toán (4.1) có thể được giải quyết bằng cách giải bài toán tối ưu sau:

$$\theta = \argmax_{\theta} \prod_{n=1}^N p(\mathbf{x}_n \mid \theta) \tag{4.3}$$

Việc tối ưu một tích thường phức tạp hơn việc tối ưu một tổng, vì vậy việc tối đa hàm mục tiêu thường được chuyển về việc tối đa log của hàm mục tiêu:

$$\theta = \argmax_{\theta} \sum_{n=1}^N \log(p(\mathbf{x}_n \mid \theta)) \tag{4.4}$$

Ôn lại một chút về hai tính chất của hàm logarit: (i) log của một tích bằng tổng của các log, và (ii) vì log là một hàm đồng biến, một biểu thức dương sẽ là lớn nhất nếu log của nó là lớn nhất, và ngược lại.

### 4.2.3 Ví dụ

**Ví dụ 1: phân phối Bernoulli**

**Bài toán:** giả sử tung một đồng xu $N$ lần và nhận được $n$ mặt *head*. Ước lượng xác suất khi tung đồng xu nhận được mặt *head*.

**Lời giải:**

Một cách trực quan, ta có thể ước lượng được rằng xác suất đó chính là $\lambda = \frac{n}{N}$. Chúng ta cùng ước lượng giá trị này sử dụng MLE.

Giả sử $\lambda$ là xác suất để nhận được một mặt *head*. Đặt $x_1, x_2, \dots, x_N$ là các đầu ra nhận được, trong đó có $n$ giá trị bằng 1 tương ứng với mặt *head* và $m = N - n$ giá trị bằng 0 tương ứng với mặt *tail*. Ta có thể suy ra ngay rằng

$$\sum_{i=1}^N x_i = n, \quad N - \sum_{i=1}^N x_i = N - n = m \tag{4.5}$$

Vì đây là một xác suất của biến ngẫu nhiên nhị phân rời rạc, ta có thể nhận thấy việc nhận được mặt *head* hay *tail* khi tung đồng xu tuân theo phân phối Bernoulli:

$$p(x_i \mid \lambda) = \lambda^{x_i}(1 - \lambda)^{1-x_i} \tag{4.6}$$

Khi đó tham số mô hình $\lambda$ có thể được ước lượng bằng việc giải bài toán tối ưu sau đây, với giả sử rằng kết quả của các lần tung đồng xu là độc lập với nhau:

$$\lambda = \argmax_{\lambda} [p(x_1, x_2, \dots, x_N \mid \lambda)] = \argmax_{\lambda} \left[\prod_{i=1}^N p(x_i \mid \lambda)\right] \tag{4.7}$$

$$= \argmax_{\lambda} \left[\prod_{i=1}^N \lambda^{x_i}(1 - \lambda)^{1-x_i}\right] = \argmax_{\lambda} \left[\lambda^{\sum_{i=1}^N x_i}(1 - \lambda)^{N-\sum_{i=1}^N x_i}\right] \tag{4.8}$$

$$= \argmax_{\lambda} [\lambda^n(1 - \lambda)^m] = \argmax_{\lambda} [n \log(\lambda) + m \log(1 - \lambda)] \tag{4.9}$$

trong (4.9), ta đã lấy log của hàm mục tiêu. Tới đây, bài toán tối ưu (4.9) có thể được giải bằng cách lấy đạo hàm của hàm mục tiêu bằng 0. Tức $\lambda$ là nghiệm của phương trình

$$\frac{n}{\lambda} - \frac{m}{1 - \lambda} = 0 \Leftrightarrow \frac{n}{\lambda} = \frac{m}{1 - \lambda} \Leftrightarrow \lambda = \frac{n}{n + m} = \frac{n}{N} \tag{4.10}$$

Vậy kết quả ta ước lượng ban đầu là có cơ sở.

**Ví dụ 2: Categorical distribution**

Một ví dụ khác phức tạp hơn một chút.

**Bài toán:** giả sử tung một viên xúc xắc sáu mặt có xác suất rơi vào các mặt có thể không đều nhau. Giả sử trong $N$ lần tung, số lượng xuất hiện các mặt thứ nhất, thứ hai, ..., thứ sáu lần lượt là $n_1, n_2, \dots, n_6$ lần với $\sum_{i=1}^6 n_i = N$. Tính xác suất rơi vào mỗi mặt ở lần tung tiếp theo. Giả sử thêm rằng $n_i > 0, \forall i = 1, \dots, 6$.

**Lời giải:**

Bài toán này có vẻ phức tạp hơn bài toán trên một chút, nhưng ta cũng có thể dự đoán được ước lượng tốt nhất của xác suất rơi vào mặt thứ $i$ là $\lambda_i = \frac{n_i}{N}$.

Mã hoá mỗi quan sát đầu ra thứ $i$ bởi một vector 6 chiều $\mathbf{x}_i \in \{0, 1\}^6$ trong đó các phần tử của nó bằng 0 trừ phần tử tương ứng với mặt quan sát được là bằng 1. Nhận thấy rằng $\sum_{i=1}^N x_i^j = n_j, \forall j = 1, 2, \dots, 6$, trong đó $x_i^j$ là thành phần thứ $j$ của vector $\mathbf{x}_i$.

Có thể thấy rằng xác suất rơi vào mỗi mặt tuân theo phân phối categorical với các tham số $\lambda_j > 0, j = 1, 2, \dots, 6$. Ta dùng $\boldsymbol{\lambda}$ để thể hiện cho cả sáu tham số này.

Với các tham số $\boldsymbol{\lambda}$, xác suất để sự kiện $\mathbf{x}_i$ xảy ra là

$$p(\mathbf{x}_i \mid \lambda) = \prod_{j=1}^6 \lambda_j^{x_i^j} \tag{4.11}$$

Khi đó, vẫn với giả sử về sự độc lập giữa các lần tung xúc xắc, ước lượng bộ tham số $\lambda$ dựa trên việc tối đa log-likelihood ta có:

$$\boldsymbol{\lambda} = \argmax_{\lambda} \left[\prod_{i=1}^N p(\mathbf{x}_i \mid \lambda)\right] = \argmax_{\lambda} \left[\prod_{i=1}^N \prod_{j=1}^6 \lambda_j^{x_i^j}\right] \tag{4.12}$$

$$= \argmax_{\lambda} \left[\prod_{j=1}^6 \lambda_j^{\sum_{i=1}^N x_i^j}\right] = \argmax_{\lambda} \left[\prod_{j=1}^6 \lambda_j^{n_j}\right] \tag{4.13}$$

$$= \argmax_{\lambda} \left[\sum_{j=1}^6 n_j \log(\lambda_j)\right] \tag{4.14}$$

Khác với bài toán (4.9) một chút, chúng ta không được quên điều kiện $\sum_{j=1}^6 \lambda_j = 1$. Ta có bài toán tối ưu có ràng buộc sau đây

$$\max_{\lambda} \sum_{j=1}^6 n_j \log(\lambda_j) \tag{4.15}$$

thoả mãn:

$$\sum_{j=1}^6 \lambda_j = 1$$

Bài toán tối ưu này có thể được giải bằng phương pháp nhân tử Lagrange (xem Phụ lục A).

Lagrangian của bài toán này là

$$\mathcal{L}(\lambda, \mu) = \sum_{j=1}^6 n_j \log(\lambda_j) + \mu\left(1 - \sum_{j=1}^6 \lambda_j\right) \tag{4.16}$$

Nghiệm của bài toán là nghiệm của hệ đạo hàm của $\mathcal{L}(.)$ theo từng biến bằng 0

$$\frac{\partial \mathcal{L}(\lambda, \mu)}{\partial \lambda_j} = \frac{n_j}{\lambda_j} - \mu = 0, \forall j = 1, 2, \dots, 6 \tag{4.17}$$

$$\frac{\partial \mathcal{L}(\lambda, \mu)}{\partial \mu} = 1 - \sum_{j=1}^6 \lambda_j = 0 \tag{4.18}$$

Từ (4.17) ta có $\lambda_j = \frac{n_j}{\mu}$. Thay vào (4.18),

$$\sum_{j=1}^6 \frac{n_j}{\mu} = 1 \Rightarrow \mu = \sum_{j=1}^6 n_j = N \tag{4.19}$$

Từ đó ta có ước lượng $\lambda_j = \frac{n_j}{N}, \forall j = 1, 2, \dots, 6$.

Qua hai ví dụ trên ta thấy MLE cho kết quả khá hợp lý.

**Ví dụ 3: Univariate normal distribution**

**Bài toán:** Khi thực hiện một phép đo, giả sử rằng rất khó để có thể đo chính xác độ dài của một vật. Thay vào đó, người ta thường đo vật đó nhiều lần rồi suy ra kết quả, với giả thiết rằng các phép đo là độc lập với nhau và kết quả mỗi phép đo là một phân phối chuẩn. Ước lượng chiều dài của vật đó dựa trên các kết quả đo được.

**Lời giải:** Vì biết rằng kết quả phép đo tuân theo phân phối chuẩn, ta sẽ cố gắng đi xây dựng phân phối chuẩn đó. Chiều dài của vật có thể được coi là giá trị mà hàm mật độ xác suất đạt giá trị cao nhất, tức khả năng rơi vào khoảng giá trị xung quanh nó là lớn nhất. Trong phân phối chuẩn, ta biết rằng hàm mật độ xác suất đạt giá trị lớn nhất tại chính kỳ vọng của phân phối đó. Chú ý rằng kỳ vọng của phân phối và kỳ vọng của dữ liệu quan sát được có thể không chính xác bằng nhau, nhưng rất gần nhau. Nếu ước lượng kỳ vọng của phân phối như cách làm dưới đây sử dụng MLE, ta sẽ thấy rằng kỳ vọng của dữ liệu chính là đánh giá tốt nhất cho kỳ vọng của phân phối.

Thật vậy, giả sử các kích thước quan sát được là $x_1, x_2, \dots, x_N$. Ta cần đi tìm một phân phối chuẩn, được mô tả bởi một giá trị kỳ vọng $\mu$ và phương sai $\sigma^2$, sao cho các giá trị $x_1, x_2, \dots, x_N$ là *likely* nhất. Ta đã biết rằng, hàm mật độ xác suất tại $x_i$ của một phân phối chuẩn có kỳ vọng $\mu$ và phương sai $\sigma^2$ là

$$p(x_i \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x_i-\mu)^2}{2\sigma^2}\right) \tag{4.20}$$

Vậy, để đánh giá $\mu$ và $\sigma$, ta sử dụng MLE với giả thiết rằng kết quả các phép đo là độc lập:

$$\mu, \sigma = \argmax_{\mu, \sigma} \left[\prod_{i=1}^N p(x_i \mid \mu, \sigma^2)\right] \tag{4.21}$$

$$= \argmax_{\mu, \sigma} \left[\frac{1}{(2\pi\sigma^2)^{N/2}} \exp\left(-\frac{\sum_{i=1}^N (x_i-\mu)^2}{2\sigma^2}\right)\right] \tag{4.22}$$

$$= \argmax_{\mu, \sigma} \left[-N \log(\sigma) - \frac{\sum_{i=1}^N (x_i-\mu)^2}{2\sigma^2} \triangleq J(\mu, \sigma)\right] \tag{4.23}$$

Ta đã lấy log của hàm bên trong dấu ngoặc vuông của (4.22) để được (4.23), phần hằng số có chứa $2\pi$ cũng đã được bỏ đi vì nó không ảnh hưởng tới kết quả.

Để tìm $\mu$ và $\sigma$, ta giải hệ phương trình đạo hàm của $J(\mu, \sigma)$ theo mỗi biến bằng không:

$$\frac{\partial J}{\partial \mu} = \frac{1}{\sigma^2} \sum_{i=1}^N (x_i - \mu) = 0 \tag{4.24}$$

$$\frac{\partial J}{\partial \sigma} = -\frac{N}{\sigma} + \frac{1}{\sigma^3} \sum_{i=1}^N (x_i - \mu)^2 = 0 \tag{4.25}$$

$$\Rightarrow \mu = \frac{\sum_{i=1}^N x_i}{N}, \quad \sigma^2 = \frac{\sum_{i=1}^N (x_i - \mu)^2}{N} \tag{4.26}$$

Kết quả thu được không có gì bất ngờ.

**Ví dụ 4: Multivariate normal distribution**

**Bài toán:** Giả sử tập dữ liệu ta thu được là các giá trị nhiều chiều $\mathbf{x}_1, \dots, \mathbf{x}_N$ tuân theo phân phối chuẩn. Hãy đánh giá các tham số, vector kỳ vọng $\boldsymbol{\mu}$ và ma trận hiệp phương sai $\boldsymbol{\Sigma}$ của phân phối này dựa trên MLE, giả sử rằng các $\mathbf{x}_1, \dots, \mathbf{x}_N$ là độc lập.

**Lời giải:** Việc chứng minh các công thức

$$\boldsymbol{\mu} = \frac{\sum_{i=1}^N \mathbf{x}_i}{N} \tag{4.27}$$

$$\boldsymbol{\Sigma} = \frac{1}{N} \sum_{i=1}^N (\mathbf{x}_i - \boldsymbol{\mu})(\mathbf{x}_i - \boldsymbol{\mu})^T \tag{4.28}$$

xin được dành lại cho bạn đọc như một bài tập nhỏ. Dưới đây là một vài gợi ý:

- Hàm mật độ xác suất của phân phối chuẩn nhiều chiều là

$$p(\mathbf{x} \mid \boldsymbol{\mu}, \boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{D/2} |\boldsymbol{\Sigma}|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1} (\mathbf{x}-\boldsymbol{\mu})\right) \tag{4.29}$$

Chú ý rằng ma trận hiệp phương sai $\boldsymbol{\Sigma}$ là xác định dương nên có nghịch đảo.

- Một vài đạo hàm theo ma trận:

$$\nabla_{\boldsymbol{\Sigma}} \log |\boldsymbol{\Sigma}| = (\boldsymbol{\Sigma}^{-1})^T \triangleq \boldsymbol{\Sigma}^{-T} \tag{4.30}$$

trong đó $\boldsymbol{\Sigma}^{-T}$ là chuyển vị của nghịch đảo.

$$\nabla_{\boldsymbol{\Sigma}} (\mathbf{x}_i - \boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1} (\mathbf{x}_i - \boldsymbol{\mu}) = -\boldsymbol{\Sigma}^{-T} (\mathbf{x}_i - \boldsymbol{\mu})(\mathbf{x}_i - \boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-T} \tag{4.31}$$

(Xem thêm Matrix Calculus, mục D.2.1 và D.2.4 tại <https://goo.gl/JKg631>.)

## 4.3 Maximum a Posteriori {#maximum-a-posteriori}

### 4.3.1 Ý tưởng

Quay lại với ví dụ 1 về tung đồng xu. Nếu tung đồng xu 5000 lần và nhận được 1000 lần *head*, ta có thể đánh giá xác suất của *head* là $1/5$ và việc đánh giá này là đáng tin vì số mẫu là lớn. Nếu tung 5 lần và chỉ nhận được 1 mặt *head*, theo MLE, xác suất để có một mặt *head* được đánh giá là $1/5$. Tuy nhiên với chỉ 5 kết quả, ước lượng này là không đáng tin, nhiều khả năng việc đánh giá đã bị overfitting. Khi tập huấn luyện quá nhỏ (*low-training*) chúng ta cần phải quan tâm tới một vài giả thiết của các tham số. Trong ví dụ này, giả thiết của chúng ta là xác suất nhận được mặt *head* phải gần $1/2$.

Maximum A Posteriori (MAP) ra đời nhằm giải quyết vấn đề này. Trong MAP, chúng ta giới thiệu một giả thiết biết trước, được gọi là *prior*, của tham số $\theta$. Từ giả thiết này, chúng ta có thể suy ra các khoảng giá trị và phân bố của tham số.

Ngược với MLE, trong MAP, chúng ta sẽ đánh giá tham số như là một xác suất có điều kiện của dữ liệu:

$$\theta = \argmax_{\theta} \underbrace{p(\theta \mid \mathbf{x}_1, \dots, \mathbf{x}_N)}_{\text{posterior}} \tag{4.32}$$

Biểu thức $p(\theta \mid \mathbf{x}_1, \dots, \mathbf{x}_N)$ còn được gọi là xác suất posterior của $\theta$. Chính vì vậy mà việc ước lượng $\theta$ theo (4.32) được gọi là Maximum A Posteriori.

Thông thường, hàm tối ưu trong (4.32) khó xác định dạng một cách trực tiếp. Chúng ta thường biết điều ngược lại, tức nếu biết tham số, ta có thể tính được hàm mật độ xác suất của dữ liệu. Vì vậy, để giải bài toán MAP, ta thường sử dụng quy tắc Bayes. Bài toán MAP thường được biến đổi thành

$$\theta = \argmax_{\theta} p(\theta \mid \mathbf{x}_1, \dots, \mathbf{x}_N) = \argmax_{\theta} \left[\frac{\overbrace{p(\mathbf{x}_1, \dots, \mathbf{x}_N \mid \theta)}^{\text{likelihood}} \overbrace{p(\theta)}^{\text{prior}}}{\underbrace{p(\mathbf{x}_1, \dots, \mathbf{x}_N)}_{\text{evidence}}}\right] \tag{4.33}$$

$$= \argmax_{\theta} [p(\mathbf{x}_1, \dots, \mathbf{x}_N \mid \theta)p(\theta)] \tag{4.34}$$

$$= \argmax_{\theta} \left[\prod_{i=1}^N p(\mathbf{x}_i \mid \theta)p(\theta)\right] \tag{4.35}$$

Đẳng thức (4.33) xảy ra theo quy tắc Bayes. Đẳng thức (4.34) xảy ra vì mẫu số của (4.33) không phụ thuộc vào tham số $\theta$. Đẳng thức (4.35) xảy ra nếu chúng ta giả thiết về sự độc lập giữa các $\mathbf{x}_i$. Chú ý rằng giả thiết độc lập thường xuyên được sử dụng.

Như vậy, điểm khác biệt lớn nhất giữa hai bài toán tối ưu MLE và MAP là việc hàm mục tiêu của MAP có thêm $p(\theta)$, tức phân phối của $\theta$. Phân phối này chính là những thông tin ta biết trước về $\theta$ và được gọi là *prior*. **Ta kết luận rằng posterior tỉ lệ thuận với tích của likelihood và prior.**

Vậy chọn *prior* thế nào? chúng ta cùng làm quen với một khái niệm mới: *conjugate prior*.

### 4.3.2 Conjugate prior

Nếu phân phối xác suất posterior $p(\theta \mid \mathbf{x}_1, \dots, \mathbf{x}_N)$ có cùng dạng (*same family*) với phân phối xác suất $p(\theta)$, prior và posterior được gọi là *conjugate distributions*, và $p(\theta)$ được gọi là *conjugate prior* cho hàm likelihood $p(\mathbf{x}_1, \dots, \mathbf{x}_N \mid \theta)$. Nghiệm của bài toán MAP và MLE có cấu trúc giống nhau.

Một vài cặp các *conjugate distributions*[^1]:

- Nếu likelihood function là một Gaussian (phân phối chuẩn), và prior cho vector kỳ vọng cũng là một Gaussian, thế thì phân phối posterior cũng là một Gaussian. Ta nói rằng Gaussian conjugate với chính nó (hay còn gọi là *self-conjugate*).

- Nếu likelihood function là một Gaussian và prior cho phương sai là một phân phối gamma[^2], phân phối posterior cũng là một Gaussian. Ta nói rằng phân phối gamma là *conjugate prior* cho phương sai của Gaussian. Chú ý rằng phương sai có thể được coi là một biến giúp đo *độ chính xác* của mô hình. Phương sai càng nhỏ thì độ chính xác càng cao.

- Phân phối Beta là conjugate của phân phối Bernoulli.

- Phân phối Dirichlet là conjugate của phân phối categorical.

### 4.3.3 Hyperparameters

Xét một ví dụ nhỏ với phân phối Bernoulli với hàm mật độ xác suất:

$$p(x \mid \lambda) = \lambda^x(1 - \lambda)^{1-x} \tag{4.36}$$

và conjugate của nó, phân phối Beta, có hàm mật độ xác suất:

$$p(\lambda) = \frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)} \lambda^{\alpha-1}(1 - \lambda)^{\beta-1} \tag{4.37}$$

Bỏ qua thừa số hằng số chỉ mang mục đích chuẩn hoá cho tích phân của hàm mật độ xác suất bằng một, ta có thể nhận thấy rằng phần còn lại của phân phối Beta có cùng họ (*family*) với phân phối Bernoulli. Cụ thể, nếu sử dụng phân phối Beta làm prior cho tham số $\lambda$, và bỏ qua phần thừa số hằng số, posterior sẽ có dạng

$$\begin{aligned} p(\lambda \mid x) &\propto p(x \mid \lambda)p(\lambda) \\ &\propto \lambda^{x+\alpha-1}(1 - \lambda)^{1-x+\beta-1} \end{aligned} \tag{4.38}$$

trong đó, $\propto$ là ký hiệu của tỉ lệ với.

Nhận thấy rằng (4.38) vẫn có dạng của một phân phối Bernoulli. Chính vì vậy mà phân phối Beta được gọi là một conjugate prior cho phân phối Bernoulli.

Trong ví dụ này, tham số $\lambda$ phụ thuộc vào hai tham số khác là $\alpha$ và $\beta$. Để tránh nhầm lẫn, hai tham số $(\alpha, \beta)$ được gọi là *siêu tham số* (*hyperparameters*).

Quay trở lại ví dụ về bài toán tung đồng xu $N$ lần có $n$ lần nhận được mặt *head* và $m = N - n$ lần nhận được mặt *tail*. Nếu sử dụng MLE, ta nhận được ước lượng $\lambda = n/N$. Nếu sử dụng MAP với prior là một Beta$[\alpha, \beta]$ thì kết quả sẽ thay đổi thế nào?

Bài toán tối ưu MAP:

$$\lambda = \argmax_{\lambda} [p(x_1, \dots, x_N \mid \lambda)p(\lambda)]$$

$$= \argmax_{\lambda} \left[\left(\prod_{i=1}^N \lambda^{x_i}(1 - \lambda)^{1-x_i}\right) \lambda^{\alpha-1}(1 - \lambda)^{\beta-1}\right]$$

$$= \argmax_{\lambda} \left[\lambda^{\sum_{i=1}^N x_i + \alpha - 1}(1 - \lambda)^{N - \sum_{i=1}^N x_i + \beta - 1}\right]$$

$$= \argmax_{\lambda} [\lambda^{n+\alpha-1}(1 - \lambda)^{m+\beta-1}] \tag{4.39}$$

Bài toán tối ưu (4.39) chính là bài toán tối ưu (4.38) với tham số thay đổi một chút. Tương tự như (4.38), nghiệm của (4.39) có thể được suy ra là

$$\lambda = \frac{n + \alpha - 1}{N + \alpha + \beta - 2} \tag{4.40}$$

Nhờ việc chọn prior phù hợp, ở đây là conjugate prior, posterior và likelihood có dạng giống nhau, khiến cho việc tối ưu bài toán MAP được thuận lợi.

Việc còn lại là chọn cặp hyperparameters $\alpha$ và $\beta$.

Chúng ta cùng xem lại hình dạng của phân phối Beta và nhận thấy rằng khi $\alpha = \beta > 1$, hàm mật độ xác suất của phân phối Beta đối xứng qua điểm 0.5 và đạt giá trị cao nhất tại 0.5. Xét <FigRef figs="4.1">Hình 4.1</FigRef>, ta nhận thấy rằng khi $\alpha = \beta > 1$, mật độ xác suất xung quanh điểm 0.5 nhận giá trị cao, điều này chứng tỏ $\lambda$ có xu hướng gần với 0.5.

Nếu ta chọn $\alpha = \beta = 1$, ta nhận được phân phối đều vì đồ thị hàm mật độ xác suất là một đường thẳng. Lúc này, xác suất của $\lambda$ tại mọi vị trí trong khoảng $[0, 1]$ là như nhau. Thực chất, nếu ta thay $\alpha = \beta = 1$ vào (4.40) ta sẽ thu được $\lambda = n/N$, đây chính là ước lượng thu được bằng MLE. MLE là một trường hợp đặc biệt của MAP khi prior là một phân phối đều.

<figure id="fig-4-1">
  <img src="/figures/ch04/fig-4-1.jpg" alt="Hình 4.1 Đồ thị hàm mật độ xác suất của phân phối Beta khi alpha bằng beta">
  <figcaption><strong>Hình 4.1:</strong> Đồ thị hàm mật độ xác suất của phân phối Beta khi α = β và nhận các giá trị khác nhau. Khi cả hai giá trị này lớn, xác suất để λ gần 0.5 sẽ cao hơn.</figcaption>
</figure>

Nếu ta chọn $\alpha = \beta = 2$, ta sẽ thu được: $\lambda = \frac{n + 1}{N + 2}$. Chẳng hạn khi $N = 5, n = 1$ như trong ví dụ. MLE cho kết quả $\lambda = 1/5$, MAP sẽ cho kết quả $\lambda = 2/7$, gần với $1/2$ hơn.

Nếu chọn $\alpha = \beta = 10$ ta sẽ có $\lambda = (1 + 9)/(5 + 18) = 10/23$. Ta thấy rằng khi $\alpha = \beta$ và càng lớn thì ta sẽ thu được $\lambda$ càng gần $1/2$. Điều này có thể dễ nhận thấy vì prior nhận giá trị rất cao tại 0.5 khi các siêu tham số $\alpha = \beta$ lớn.

### 4.3.4 MAP giúp tránh overfitting

Việc chọn các hyperparameter thường được dựa trên thực nghiệm, chẳng hạn bằng cross-validation. Việc thử nhiều bộ tham số rồi chọn ra bộ tốt nhất là việc mà các kỹ sư machine learning thường xuyên phải đối mặt. Cũng giống như việc chọn regularization parameter để tránh overfitting vậy.

Nếu viết lại bài toán MAP dưới dạng:

$$\theta = \argmax_{\theta} p(\mathbf{X} \mid \theta)p(\theta) \tag{4.41}$$

$$= \argmax_{\theta} \left[\underbrace{\log p(\mathbf{X} \mid \theta)}_{\text{likelihood}} + \underbrace{\log p(\theta)}_{\text{prior}}\right] \tag{4.42}$$

ta có thể thấy rằng hàm mục tiêu có dạng $\mathcal{L}(\theta) + \lambda R(\theta)$ giống như trong regularization, với hàm log-likelihood đóng vai trò như hàm mất mát $\mathcal{L}(\theta)$, và log của prior đóng vai trò như hàm $R(\theta)$. Ta có thể nói rằng, MAP chính là một phương pháp giúp tránh overfitting trong các mô hình machine learning thống kê. MAP đặc biệt hữu ích khi tập huấn luyện là nhỏ.

## 4.4 Tóm tắt {#tom-tat}

- Khi sử dụng các mô hình thống kê machine learning, chúng ta thường xuyên phải ước lượng các tham số của mô hình $\theta$, đại diện cho các tham số của các phân phối xác suất. Có hai phương pháp phổ biến được sử dụng để ước lượng $\theta$ là Maximum Likelihood Estimation (MLE) và Maximum A Posterior Estimation (MAP).

- Với MLE, việc xác định tham số $\theta$ được thực hiện bằng cách đi tìm các tham số sao cho xác suất của tập huấn luyện, hay còn gọi là likelihood, là lớn nhất:

$$\theta = \argmax_{\theta} p(\mathbf{x}_1, \dots, \mathbf{x}_N \mid \theta) \tag{4.43}$$

- Để giải bài toán tối ưu này, giả thiết các dữ liệu $\mathbf{x}_i$ độc lập thường được sử dụng. Và bài toán MLE trở thành:

$$\theta = \argmax_{\theta} \prod_{i=1}^N p(\mathbf{x}_i \mid \theta) \tag{4.44}$$

- Với MAP, các tham số được đánh giá bằng cách tối đa posterior:

$$\theta = \argmax_{\theta} p(\theta \mid \mathbf{x}_1, \dots, \mathbf{x}_N) \tag{4.45}$$

- Quy tắc Bayes và giả thiết về sự độc lập của dữ liệu thường được sử dụng:

$$\theta = \argmax_{\theta} \left[\prod_{i=1}^N p(\mathbf{x}_i \mid \theta)p(\theta)\right] \tag{4.46}$$

Hàm mục tiêu ở đây chính là tích của likelihood và prior.

- Prior thường được chọn dựa trên các thông tin biết trước của tham số, và phân phối được chọn thường là các conjugate distribution với likelihood, tức các phân phối khiến việc nhân thêm prior vẫn giữ được cấu trúc giống như likelihood.

- MAP có thể được coi là một phương pháp giúp tránh overfitting. MAP thường mang lại hiệu quả cao hơn MLE với trường hợp có ít dữ liệu huấn luyện.

[^1]: Đọc thêm: Conjugate prior–Wikipedia (<https://goo.gl/E2SHbD>).

[^2]: Gamma distribution–Wikipedia, (<https://goo.gl/kdWd2R>).
