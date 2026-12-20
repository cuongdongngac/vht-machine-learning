---
title: "Chương 17: Content-based recommendation system"
description: "Chương 17: Content-based recommendation system — long tail, utility matrix, item profile, ridge regression cho mỗi user, MovieLens 100k."
---

# Chương 17: Content-based recommendation system

## 17.1 Giới thiệu {#gioi-thieu}

Recommendation system là một mảng khá rộng của machine learning, và có *tuổi đời* ít hơn so với classification hay regression vì internet mới chỉ thực sự bùng nổ khoảng 10-15 năm gần đây. Có hai thực thể chính trong một recommendation system là *user* và *item*. *User* là *người dùng*; *item* là *sản phẩm*, ví dụ như các bộ phim, bài hát, cuốn sách, clip, hoặc cũng có thể là các người dùng khác trong bài toán gợi ý kết bạn. *Mục đích chính* của các *recommender system* là *dự đoán mức độ quan tâm* của một người dùng tới một sản phẩm nào đó, qua đó có chiến lược *recommendation* phù hợp.

### 17.1.1 Hiện tượng *long tail* trong thương mại

Chúng ta cùng đi vào việc so sánh *điểm khác nhau căn bản* giữa các *cửa hàng thực* và các *cửa hàng điện tử*, xét trên khía cạnh *lựa chọn sản phẩm để quảng bá*. Ở đây, chúng ta *tạm quên* đi khía cạnh *có cảm giác thật chạm vào sản phẩm* của các cửa hàng thực. Hãy cùng tập trung vào phần làm thế nào để quảng bá đúng sản phẩm tới đúng khách hàng.

Có thể các bạn đã biết tới *Nguyên lý Pareto (hay quy tắc 20/80)* (<https://goo.gl/NujWjH>): *phần lớn kết quả được gây ra bởi phần nhỏ nguyên nhân*. Phần lớn số từ sử dụng hàng ngày chỉ là một phần nhỏ số từ trong bộ từ điển. Phần lớn của cải được sở hữu bởi phần nhỏ số người. Khi làm thương mại cũng vậy, những sản phẩm bán chạy nhất chỉ chiếm phần nhỏ tổng số sản phẩm.

Các *cửa hàng thực* thường có hai khu vực, một là khu trưng bày, hai là kho. Nguyên tắc dễ thấy để đạt doanh thu cao là trưng ra các sản phẩm phổ biến nhất ở những nơi dễ nhìn thấy và cất những sản phẩm ít phổ biến trong kho. Cách làm này có một hạn chế rõ rệt: những sản phẩm được trưng ra mang tính phổ biến chứ chưa chắc đã phù hợp với một khách hàng cụ thể. Một cửa hàng có thể có món hàng một khách hàng tìm kiếm nhưng có thể không bán được vì khách hàng không nhìn thấy sản phẩm đó trên giá; việc này dẫn đến việc khách hàng không tiếp cận được sản phẩm ngay cả khi chúng đã được trưng ra. Ngoài ra, vì không gian có hạn, cửa hàng không thể trưng ra tất cả các sản phẩm mà mỗi loại chỉ đưa ra một số lượng nhỏ. Ở đây, phần lớn doanh thu (80%) đến từ phần nhỏ số sản phẩm phổ biến nhất (20%). Nếu sắp xếp các sản phẩm của cửa hàng theo doanh số từ cao đến thấp, ta sẽ nhận thấy có thể phần nhỏ các sản phẩm tạo ra phần lớn doanh số; và một danh sách dài phía sau chỉ tạo ra một lượng đóng góp nhỏ. Hiện tượng này còn được gọi là *long tail phenomenon*, tức phần *đuôi dài* của những sản phẩm ít phổ biến.

Với các *cửa hàng điện tử*, *nhược điểm trên hoàn toàn có thể tránh được*. Vì *gian trưng bày* của các *cửa hàng điện tử* *gần như là vô tận*, *mọi sản phẩm đều có thể được trưng ra*. Hơn nữa, *việc sắp xếp online* là *linh hoạt, tiện lợi* với *chi phí chuyển đổi gần như bằng 0* khiến việc *mang đúng sản phẩm tới khách hàng* trở nên thuận tiện hơn. Doanh thu, vì thế có thể được tăng lên.

### 17.1.2 Hai nhóm chính của recommendation system

Các recommendation system thường được chia thành hai nhóm lớn:

1. *Content-based system*: khuyến nghị dựa trên đặc tính của sản phẩm. Ví dụ, một người dùng xem rất nhiều các bộ phim về cảnh sát hình sự, vậy thì gợi ý một bộ phim trong cơ sở dữ liệu có chung đặc tính *hình sự* tới người dùng này, ví dụ phim *Người phán xử*. Cách tiếp cận này yêu cầu việc sắp xếp các sản phẩm vào từng nhóm hoặc đi tìm các đặc trưng của từng sản phẩm. Tuy nhiên, có những sản phẩm không có nhóm cụ thể và việc xác định nhóm hoặc đặc trưng của từng sản phẩm đôi khi là bất khả thi.
2. *Collaborative filtering*: hệ thống khuyến nghị các sản phẩm dựa trên sự *tương quan (similarity)* giữa các người dùng và/hoặc sản phẩm. *Có thể hiểu rằng* ở nhóm này một sản phẩm được *khuyến nghị* tới một người dùng dựa trên những người dùng có *hành vi tương tự*. *Ví dụ*, ba người dùng A, B, C đều thích các bài hát của *Noo Phước Thịnh*. Ngoài ra, hệ thống biết rằng người dùng B, C cũng thích các bài hát của *Bích Phương* nhưng chưa có thông tin về việc liệu người dùng A có thích *Bích Phương* hay không. Dựa trên thông tin của những người dùng tương tự là B và C, hệ thống có thể dự đoán rằng A cũng thích *Bích Phương* và gợi ý các bài hát của ca sĩ này tới A.

Trong chương này, chúng ta sẽ làm quen với nhóm thứ nhất, *content-based system*. Nhóm thứ hai, *collaborative filtering*, sẽ được thảo luận trong các chương còn lại của phần.

## 17.2 Utility matrix {#utility-matrix}

Như đã đề cập, có hai thực thể chính trong các recommendation system là *user* và *item*. Mỗi *user* sẽ có *mức độ quan tâm* (*degree of preference*) tới từng *item* khác nhau. *Mức độ quan tâm* này, *nếu đã biết trước*, được gán cho một giá trị ứng với mỗi cặp *user-item*. Thông tin về mức độ quan tâm của một *user* tới một *item* có thể được thu thập thông qua một hệ thống đánh giá (*review* và *rating*); hoặc có thể dựa trên việc *user* đã click vào thông tin của *item* trên website; hoặc có thể dựa trên việc thời gian và số lần một *user* xem thông tin của một *item*. Các ví dụ trong phần này đều dựa trên hệ thống *rating*.

### 17.2.1 Ví dụ về utility matrix

Với một hệ thống *rating*, *mức độ quan tâm* của một *user* tới một *item* được đo bằng giá trị *user* đó đã đánh giá cho *item* đó, chẳng hạn số sao trên tổng cộng năm sao. *Tập hợp tất cả các rating, bao gồm cả những giá trị chưa biết cần được dự đoán, tạo nên một ma trận gọi là ma trận utility.* Xét ví dụ như trong <FigRef figs="17.1">Hình 17.1</FigRef>. Trong ví dụ này, có sáu *user* A, B, C, D, E, F và năm bài hát. Các ô màu xanh thể hiện việc một *user* đã đánh giá một bài hát với *rating* từ 0 (*không thích*) đến 5 (*rất thích*). Các ô có dấu '?' màu xám tương ứng với các ô chưa có dữ liệu. Công việc của một recommendation system là dự đoán giá trị tại các ô màu xám này, từ đó *đưa ra gợi ý* cho *user*. Vì vậy, bài toán recommendation system đôi khi được coi là bài toán *hoàn thiện ma trận* (*matrix completion*).

<figure id="fig-17-1">
  <img src="/figures/ch17/fig-17-1.jpg" alt="Hình 17.1 Ví dụ về utility matrix">
  <figcaption><strong>Hình 17.1:</strong> Ví dụ về utility matrix với hệ thống khuyến nghị bài hát. Các bài hát (<em>item</em>) được người dùng (<em>user</em>) đánh giá theo mức độ từ 0 đến 5 sao. Các dấu '?' nền màu xám ứng với việc dữ liệu chưa tồn tại trong cơ sở dữ liệu. Recommendation system cần phải <em>tự điền</em> các giá trị này.</figcaption>
</figure>

Trong ví dụ đơn giản này, dễ nhận thấy có hai thể loại nhạc khác nhau: ba bài đầu là nhạc *bolero* và hai bài sau là nhạc *thiếu nhi*. Từ dữ liệu này, ta cũng có thể đoán được rằng A, B thích thể loại nhạc *Bolero*; trong khi C, D, E, F thích thể loại nhạc *Thiếu nhi*. Từ đó, một hệ thống tốt nên gợi ý *Cỏ úa* cho B; *Vùng lá me bay* cho A; *Em yêu trường em* cho D, E, F. Giả sử chỉ có hai thể loại nhạc này, khi có một bài hát mới, ta chỉ cần phân lớp nó vào thể loại nào, từ đó đưa ra gợi ý với từng *user*.

Thông thường, có rất nhiều *user* và *item* trong hệ thống, và mỗi *user* thường chỉ *rate* một số lượng rất nhỏ các *item*, thậm chí có những *user* không *rate item* nào. Vì vậy, lượng ô màu xám của ma trận utility thường là rất lớn, và lượng các ô đã được điền là *một số rất nhỏ*.

Rõ ràng rằng càng nhiều ô được điền thì độ chính xác của hệ thống sẽ càng được cải thiện. Vì vậy, các hệ thống luôn khuyến khích *user* bày tỏ sự quan tâm của họ tới các *item* thông qua việc đánh giá các *item* đó. Việc đánh giá các *item*, vì thế, không những giúp các *user* khác biết được chất lượng của *item* đó mà còn giúp hệ thống biết được sở thích của *user*, qua đó có chính sách quảng cáo hợp lý.

### 17.2.2 Xây dựng ma trận utility

Không có ma trận utility, hệ thống gần như không thể *gợi ý* được *item* tới *user*, ngoài cách luôn luôn *gợi ý* các *item* phổ biến nhất. Vì vậy, trong các recommender system, việc xây dựng ma trận utility là *tối quan trọng*. Tuy nhiên, việc xây dựng ma trận này thường gặp nhiều khó khăn. Có hai hướng tiếp cận phổ biến để xác định giá trị *rating* cho mỗi cặp *user-item* trong utility matrix:

1. *Nhờ user đánh giá item.* Amazon luôn *nhờ user* đánh giá các *item* của họ bằng cách gửi các email nhắc nhở nhiều lần. Tuy nhiên, *cách tiếp cận này cũng có một vài hạn chế*, vì thường thì *user* ít khi đánh giá sản phẩm. Và nếu có, đó có thể là những đánh giá *thiên lệch* bởi những người sẵn sàng *đánh giá*.
2. Hướng tiếp cận thứ hai là dựa trên *hành vi* của *user*. Nếu một *user* mua một *item* trên Amazon, xem một clip trên Youtube (có thể là nhiều lần), hay đọc một bài báo, có thể khẳng định *user* đó *có xu hướng thích item* đó. Facebook cũng dựa trên việc bạn *like* những nội dung nào để hiển thị trên *newsfeed* của bạn những nội dung liên quan. Bạn càng đam mê Facebook, Facebook càng được hưởng lợi, thế nên nó luôn mang tới bạn những thông tin mà *khả năng cao* là bạn *muốn* đọc. Thường thì với cách này, ta chỉ xây dựng được một ma trận với các thành phần là $1$ và $0$, với $1$ thể hiện *user* thích *item*, $0$ thể hiện chưa có thông tin. Trong trường hợp này, $0$ không có nghĩa là thấp hơn $1$, nó chỉ có nghĩa là *user* chưa cung cấp thông tin. Chúng ta cũng có thể xây dựng ma trận với các giá trị cao hơn $1$ thông qua thời gian hoặc số lượt mà *user* xem một *item* nào đó. Ngoài ra, đôi khi nút *dislike* cũng mang lại những lợi ích nhất định cho hệ thống, lúc này có thể gán giá trị tương ứng bằng $-1$.

## 17.3 Content-based recommendation {#content-based}

### 17.3.1 Xây dựng *item profile*

Trong các hệ thống *content-based*, tức dựa trên *nội dung* của mỗi *item*, chúng ta cần xây dựng một bộ *hồ sơ* (*profile*) cho mỗi *item*. *Profile* này được biểu diễn dưới dạng toán học là một *vector đặc trưng*. Trong những trường hợp đơn giản, vector này được trực tiếp trích xuất từ *item*. Ví dụ, xem xét các thông tin của một bài hát mà có thể được sử dụng trong các recommendation system:

1. *Ca sĩ.* Cùng là bài *Thành phố buồn* nhưng có người thích bản của Đan Nguyên, có người lại thích bản của Đàm Vĩnh Hưng.
2. *Nhạc sĩ sáng tác.* Cùng là nhạc trẻ nhưng có người thích Phan Mạnh Quỳnh, người khác lại thích MTP.
3. *Năm sáng tác.* Một số người thích nhạc xưa cũ hơn nhạc hiện đại.
4. *Thể loại.* Quan họ và Bolero sẽ có thể thu hút những nhóm người khác nhau.

Có rất nhiều đặc trưng khác của một bài hát có thể được sử dụng. Ngoại trừ *Thể loại* khó định nghĩa, các yếu tố khác đều có thể được xác định rõ ràng.

Trong ví dụ ở <FigRef figs="17.1">Hình 17.1</FigRef>, chúng ta đơn giản hoá bài toán bằng việc xây dựng một vector đặc trưng hai chiều cho mỗi bài hát: chiều thứ nhất là mức độ *Bolero*, chiều thứ hai là mức độ *Thiếu nhi* của bài đó. Gọi các vector đặc trưng cho mỗi bài hát là $\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3, \mathbf{x}_4, \mathbf{x}_5$. Giả sử các vector đặc trưng (ở dạng cột) cho mỗi bài hát được cho trong <FigRef figs="17.2">Hình 17.2</FigRef>. Ở đây, chúng ta tạm coi các vector này đã được xác định bằng một cách nào đó.

<figure id="fig-17-2">
  <img src="/figures/ch17/fig-17-2.jpg" alt="Hình 17.2 Utility matrix với feature vector và user models">
  <figcaption><strong>Hình 17.2:</strong> Giả sử feature vector cho mỗi sản phẩm được cho trong cột cuối cùng. Với mỗi người dùng, chúng ta cần tìm một mô hình θ<sub>i</sub> tương ứng sao cho mô hình thu được là tốt nhất.</figcaption>
</figure>

Tương tự như thế, hành vi của mỗi *user* cũng có thể được mô hình hoá dưới dạng tập các tham số $\theta$. Dữ liệu huấn luyện để xây dựng mỗi mô hình $\theta_u$ là các cặp (*item profile*, *rating*) tương ứng với các *item* mà *user* đó đã đánh giá. Việc điền các giá trị còn thiếu trong ma trận utility chính là việc dự đoán mức độ quan tâm khi áp dụng mô hình $\theta_u$ lên chúng. Đầu ra này có thể được viết dưới dạng một hàm $f(\theta_u, \mathbf{x}_i)$. Việc lựa chọn dạng của $f(\theta_u, \mathbf{x}_i)$ tuỳ thuộc vào mỗi bài toán. Trong chương này, chúng ta sẽ quan tâm tới dạng đơn giản nhất–dạng tuyến tính.

### 17.3.2 Xây dựng hàm mất mát

Giả sử rằng số lượng *user* là $N$, số lượng *item* là $M$. Ma trận *profile* $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_M] \in \mathbb{R}^{d \times M}$, và ma trận utility là $\mathbf{Y} \in \mathbb{R}^{M \times N}$. Thành phần ở hàng thứ $m$, cột thứ $n$ của $\mathbf{Y}$ là *mức độ quan tâm* (ở đây là số sao đã *rate*) của *user* thứ $n$ lên *item* thứ $m$ mà hệ thống đã thu thập được. Ma trận $\mathbf{Y}$ bị khuyết rất nhiều thành phần tương ứng với các giá trị mà hệ thống cần dự đoán. Thêm nữa, gọi $\mathbf{R}$ là ma trận *rated or not* thể hiện việc một *user* đã đánh giá một *item* hay chưa. Cụ thể, $r_{mn}$ bằng 1 nếu *item* thứ $m$ đã được đánh giá bởi *user* thứ $n$, bằng 0 trong trường hợp ngược lại.

**Mô hình tuyến tính**

Giả sử rằng ta có thể tìm được một mô hình cho mỗi *user*, được minh hoạ bởi một vector cột hệ số $\mathbf{w}_n \in \mathbb{R}^d$ và bias $b_n$ sao cho *mức độ quan tâm* của một *user* tới một *item* có thể tính được bằng một hàm tuyến tính:

$$y_{mn} = \mathbf{w}_n^T\mathbf{x}_m + b_n \tag{17.1}$$

Xét một *user* thứ $n$ *bất kỳ*, nếu ta coi *tập huấn luyện* là *tập hợp các thành phần đã được điền* của $\mathbf{y}_n$ (cột thứ $n$ của ma trận $\mathbf{Y}$), ta có thể xây dựng hàm mất mát tương tự như *ridge regression* (*linear regression* với $l_2$ regularization) như sau:

$$\mathcal{L}_n(\mathbf{w}_n, b_n) = \frac{1}{2s_n}\sum_{m: r_{mn}=1}(\mathbf{w}_n^T\mathbf{x}_m + b_n - y_{mn})^2 + \frac{\lambda}{2s_n}\lVert\mathbf{w}_n\rVert_2^2 \tag{17.2}$$

trong đó, thành phần thứ hai là regularization và $\lambda$ là một tham số dương; $s_n$ là số lượng các *item* mà *user* thứ $n$ đã đánh giá, là *tổng các phần tử trên cột thứ $n$ của ma trận $\mathbf{R}$*, tức $s_n = \sum_{m=1}^M r_{mn}$. Chú ý rằng regularization thường không được áp dụng lên bias $b_n$.

Vì biểu thức hàm mất mát (17.2) chỉ phụ thuộc vào các *item* đã được đánh giá, ta có thể rút gọn nó bằng cách đặt $\hat{\mathbf{y}}_n \in \mathbb{R}^{s_n}$ là *vector con* của $\mathbf{y}_n$, được xây dựng bằng cách trích các thành phần khác dấu '?' ở cột thứ $n$ của $\mathbf{Y}$. Đồng thời, đặt $\hat{\mathbf{X}}_n \in \mathbb{R}^{d \times s_n}$ là *ma trận con* của ma trận đặc trưng $\mathbf{X}$, được tạo bằng cách trích các cột tương ứng với các *item* đã được đánh giá bởi *user* thứ $n$. (*Xem ví dụ phía dưới để hiểu rõ hơn*). Khi đó, biểu thức hàm mất mát của mô hình cho *user* thứ $n$ được viết gọn thành:

$$\mathcal{L}_n(\mathbf{w}_n, b_n) = \frac{1}{2s_n}\lVert\hat{\mathbf{X}}_n^T\mathbf{w}_n + b_n\mathbf{e}_n - \hat{\mathbf{y}}_n\rVert_2^2 + \frac{\lambda}{2s_n}\lVert\mathbf{w}_n\rVert_2^2 \tag{17.3}$$

trong đó, $\mathbf{e}_n$ là vector cột với tất cả các thành phần là 1. Đây chính xác là hàm mất mát của ridge regression. Cặp nghiệm $\mathbf{w}_n, b_n$ có thể được tìm thông qua các thuật toán gradient descent. Trong chương này, chúng ta sẽ trực tiếp sử dụng class `Ridge` trong `sklearn.linear_model`. Có một điểm đáng lưu ý ở đây là $\mathbf{w}_n$ chỉ được xác định nếu *user* thứ $n$ đã đánh giá ít nhất một sản phẩm.

Chúng ta cùng theo dõi ví dụ nhỏ sau đây.

### 17.3.3 Ví dụ về hàm mất mát cho user E

Quay trở lại với ví dụ trong <FigRef figs="17.2">Hình 17.2</FigRef>, ma trận đặc trưng cho các *item* (mỗi cột tương ứng với một *item*) là

$$\mathbf{X} = \begin{bmatrix} 0.99 & 0.91 & 0.95 & 0.01 & 0.03 \\ 0.02 & 0.11 & 0.05 & 0.99 & 0.98 \end{bmatrix} \tag{17.4}$$

Xét trường hợp của *user* E với $n = 5$, $\mathbf{y}_5 = [1, ?, ?, 4, ?]^T \Rightarrow \mathbf{r}_5 = [1, 0, 0, 1, 0]^T$. Vì E mới chỉ đánh giá *item* thứ nhất và thứ tư nên $s_5 = 2$. Hơn nữa,

$$\hat{\mathbf{X}}_5 = \begin{bmatrix} 0.99 & 0.01 \\ 0.02 & 0.99 \end{bmatrix}, \hat{\mathbf{y}}_5 = \begin{bmatrix} 1 \\ 4 \end{bmatrix}, \mathbf{e}_5 = \begin{bmatrix} 1 \\ 1 \end{bmatrix} \tag{17.5}$$

Khi đó, hàm mất mát cho hệ số tương ứng với *user* E là:

$$\mathcal{L}_5(\mathbf{w}_5, b_5) = \frac{1}{4}\left\lVert\begin{bmatrix} 0.99 & 0.02 \\ 0.01 & 0.99 \end{bmatrix}^T\mathbf{w}_5 + b_5\begin{bmatrix} 1 \\ 1 \end{bmatrix} - \begin{bmatrix} 1 \\ 4 \end{bmatrix}\right\rVert_2^2 + \frac{\lambda}{4}\lVert\mathbf{w}_5\rVert_2^2 \tag{17.6}$$

Chúng ta sẽ áp dụng những phân tích trên đây để đi tìm nghiệm cho một bài toán gần với thực tế dưới đây.

## 17.4 Bài toán với cơ sở dữ liệu MovieLens 100k {#movielens}

### 17.4.1 Cơ sở dữ liệu MovieLens 100k

Bộ cơ sở dữ liệu MovieLens 100k (<https://goo.gl/BzHgtq>) được công bố năm 1998 bởi GroupLens (<https://grouplens.org>). Bộ cơ sở dữ liệu này bao gồm 100,000 (100k) đánh giá từ 943 *user* cho 1682 bộ phim. Các bạn cũng có thể tìm thấy các bộ cơ sở dữ liệu tương tự với khoảng 1M, 10M, 20M đánh giá.

Sau khi download và giải nén, chúng ta sẽ thu được rất nhiều các file nhỏ, chúng ta chỉ cần quan tâm các file sau:

- `u.data`: Chứa toàn bộ các đánh giá của 943 người dùng cho 1682 bộ phim. Mỗi người dùng đánh giá ít nhất 20 movie. Thông tin về thời điểm đánh giá cũng được cho nhưng chúng ta không sử dụng trong ví dụ này.
- `ua.base`, `ua.test`, `ub.base`, `ub.test`: là hai cách chia toàn bộ dữ liệu ra thành hai tập con, một cho huấn luyện, một cho kiểm thử. Chúng ta sẽ thực hành trên `ua.base` và `ua.test`. Bạn đọc có thể thử với cách chia dữ liệu còn lại.
- `u.user`: Chứa thông tin về người dùng, bao gồm: id, tuổi, giới tính, nghề nghiệp, zipcode (vùng miền), vì những thông tin này cũng có thể ảnh hưởng tới sở thích của các người dùng. Tuy nhiên, trong ví dụ này, chúng ta sẽ không sử dụng các thông tin này, trừ thông tin về *id* để xác định các *user* khác nhau.
- `u.genre`: Chứa tên của 19 thể loại phim. Các thể loại bao gồm: `unknown`, `Action`, `Adventure`, `Animation`, `Children's`, `Comedy`, `Crime`, `Documentary`, `Drama`, `Fantasy`, `Film-Noir`, `Horror`, `Musical`, `Mystery`, `Romance`, `Sci-Fi`, `Thriller`, `War`, `Western`,
- `u.item`: thông tin về mỗi bộ phim. Một vài dòng đầu tiên của file:

```text
1|Toy Story (1995)|01-Jan-1995||http://us.imdb.com/M/title-exact?Toy%20Story%20(1995)|0|0|0|1|1|1|0|0|0|0|0|0|0|0|0|0|0|0|0
2|GoldenEye (1995)|01-Jan-1995||http://us.imdb.com/M/title-exact?GoldenEye%20(1995)|0|1|1|0|0|0|0|0|0|0|0|0|0|0|0|0|1|0|0
3|Four Rooms (1995)|01-Jan-1995||http://us.imdb.com/M/title-exact?Four%20Rooms%20(1995)|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|1|0|0
4|Get Shorty (1995)|01-Jan-1995||http://us.imdb.com/M/title-exact?Get%20Shorty%20(1995)|0|1|0|0|0|1|0|0|1|0|0|0|0|0|0|0|0|0|0
```

Trong mỗi dòng, chúng ta sẽ thấy *id* của phim, tên phim, ngày phát hành, link trên imdb, và các số nhị phân $0$, $1$ phía cuối để chỉ ra bộ phim thuộc các thể loại nào trong 19 thể loại đã cho trong `u.genre`. Một bộ phim có thể thuộc nhiều thể loại khác nhau. Thông tin về thể loại này sẽ được dùng để xây dựng item profiles.

Với cơ sở dữ liệu này, chúng ta sẽ sử dụng thêm thư viện pandas (<http://pandas.pydata.org>) để đọc dữ liệu.

```python
from __future__ import print_function
import numpy as np
import pandas as pd
# Reading user file:
u_cols = ['user_id', 'age', 'sex', 'occupation', 'zip_code']
users = pd.read_csv('ml-100k/u.user', sep='|', names=u_cols)
n_users = users.shape[0]
print('Number of users:', n_users)

#Reading ratings file:
r_cols = ['user_id', 'movie_id', 'rating', 'unix_timestamp']

ratings_base = pd.read_csv('ml-100k/ua.base', sep='\t', names=r_cols)
ratings_test = pd.read_csv('ml-100k/ua.test', sep='\t', names=r_cols)

rate_train = ratings_base.as_matrix()
rate_test = ratings_test.as_matrix()

print('Number of traing rates:', rate_train.shape[0])
print('Number of test rates:', rate_test.shape[0])
```

*Kết quả:*

```text
Number of users: 943
Number of traing rates: 90570
Number of test rates: 9430
```

Vì ta đang dựa trên thể loại của phim để xây dựng profile, ta sẽ chỉ quan tâm tới 19 giá trị nhị phân ở cuối mỗi hàng:

```python
X0 = items.as_matrix()
X_train_counts = X0[:, -19:]
```

### 17.4.2 Xây dựng item profiles

Công việc quan trọng trong content-based recommendation system là xây dựng profile cho mỗi item, tức vector đặc trưng cho mỗi *item*. Trước hết, chúng ta cần load toàn bộ thông tin về các *item* vào biến `items`:

```python
#Reading items file:
i_cols = ['movie id', 'movie title' ,'release date','video release date', 'IMDb URL', 'unknown', 'Action', 'Adventure', 'Animation', 'Children\'s', 'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']

items = pd.read_csv('ml-100k/u.item', sep='|', names=i_cols)

n_items = items.shape[0]
print('Number of items:', n_items)
```

*Kết quả:*

```text
Number of items: 1682
```

Tiếp theo, chúng ta hiển thị một số hàng đầu tiên của ma trận `rate_train`

```python
print(rate_train[:4, :])
```

*Kết quả:*

```text
[[ 1 1 5 874965758]
[ 1 2 3 876893171]
[ 1 3 4 878542960]
[ 1 4 3 876893119]]
```

Hàng thứ nhất được hiểu là *user* thứ nhất đánh giá *movie* thứ nhất 5 sao. Cột cuối cùng là một số chỉ thời điểm đánh giá, chúng ta sẽ bỏ qua thông số này.

Tiếp theo, chúng ta sẽ xây dựng feature vector cho mỗi item dựa trên ma trận thể loại phim và feature TF-IDF (<https://goo.gl/bpDdQ8>) trong thư viện `sklearn`.

```python
#tfidf
from sklearn.feature_extraction.text import TfidfTransformer
transformer = TfidfTransformer(smooth_idf=True, norm ='l2')
X = transformer.fit_transform(X_train_counts.tolist()).toarray()
```

Sau bước này, mỗi hàng của `X` tương ứng với vector đặc trưng của một bộ phim.

### 17.4.3 Tìm mô hình cho mỗi user

Với mỗi người dùng, chúng ta cần đi tìm những bộ phim nào mà người dùng đó đã đánh giá, và giá trị của các *rating* đó.

```python
def get_items_rated_by_user(rate_matrix, user_id):
    """
    return (item_ids, scores)
    """
    y = rate_matrix[:,0] # all users
    # item indices rated by user_id
    # we need to +1 to user_id since in the rate_matrix, id starts from 1
    # but id in python starts from 0
    ids = np.where(y == user_id +1)[0]
    item_ids = rate_matrix[ids, 1] - 1 # index starts from 0
    scores = rate_matrix[ids, 2]
    return (item_ids, scores)
```

Bây giờ, ta có thể đi tìm các hệ số của Ridge Regression cho mỗi người dùng:

```python
from sklearn.linear_model import Ridge
from sklearn import linear_model
d = X.shape[1] # data dimension
W = np.zeros((d, n_users))
b = np.zeros(n_users)
for n in range(n_users):
    ids, scores = get_items_rated_by_user(rate_train, n)
    model = Ridge(alpha=0.01, fit_intercept = True)
    Xhat = X[ids, :]
    model.fit(Xhat, scores)
    W[:, n] = model.coef_
    b[n] = model.intercept_
```

Sau khi tính được các hệ số `W` và `b`, *rating* mà mỗi người dùng đánh giá mỗi bộ phim được dự đoán bằng cách:

```python
# predicted scores
Yhat = X.dot(W) + b
```

Dưới đây là một ví dụ với người dùng có `id` là `10`.

```python
n = 10
np.set_printoptions(precision=2) # 2 digits after .
ids, scores = get_items_rated_by_user(rate_test, n)
print('Rated movies ids :', ids )
print('True ratings :', scores)
print('Predicted ratings:', Yhat[ids, n])
```

*Kết quả:*

```text
Rated movies ids : [ 37 109 110 226 424 557 722 724 731 739]
True ratings : [3 3 4 3 4 3 5 3 3 4]
Predicted ratings: [3.18 3.13 3.42 3.09 3.35 5.2  4.01 3.35 3.42 3.72]
```

### 17.4.4 Đánh giá mô hình

Để đánh giá mô hình tìm được, chúng ta sẽ sử dụng Root Mean Squared Error (RMSE), tức căn bậc hai của trung bình cộng bình phương của lỗi.

```python
def evaluate(Yhat, rates, W, b):
    se = cnt = 0
    for n in xrange(n_users):
        ids, scores_truth = get_items_rated_by_user(rates, n)
        scores_pred = Yhat[ids, n]
        e = scores_truth - scores_pred
        se += (e*e).sum(axis = 0)
        cnt += e.size
    return np.sqrt(se/cnt)
print('RMSE for training: %.2f' %evaluate(Yhat, rate_train, W, b))
print('RMSE for test : %.2f' %evaluate(Yhat, rate_test, W, b))
```

*Kết quả:*

```text
RMSE for training: 0.91
RMSE for test : 1.27
```

Như vậy, với training set, sai số vào khoảng 0.91 (sao); với test set, sai số lớn hơn một chút, khoảng 1.27. Các kết quả này chưa thực sự tốt vì mô hình đã được đơn giản hoá quá nhiều. Kết quả tốt hơn có thể được thấy trong các chương tiếp theo về collaborative filtering.

## 17.5 Thảo luận {#thao-luan}

- Content-based recommendation system là phương pháp đơn giản nhất trong các hệ thống recommendation system. Đặc điểm của phương pháp này là việc xây dựng mô hình cho mỗi *user* không phụ thuộc vào các *user* khác.
- Việc xây dựng mô hình cho mỗi *user* có thể được coi như bài toán regression hoặc classification với dữ liệu huấn luyện là các cặp (*item profile*, *rating*) mà *user* đó đã đánh giá. *Item profile* không phụ thuộc vào *user* mà phụ thuộc vào các đặc điểm mô tả của *item* hoặc cũng có thể được xác định bằng cách yêu cầu người dùng gắn *tag*.
- Source code trong chương này có thể được tìm thấy tại <https://goo.gl/u9M3vb>.

### Đọc thêm

1. *Recommendation Systems–Stanford InfoLab* (<https://goo.gl/P1pesC>).
2. *Recommendation systems–Machine Learning, Andrew Ng* (<https://goo.gl/jdFvej>).
3. *Content Based Recommendations–Stanford University* (<https://goo.gl/3wnbZ4>).
