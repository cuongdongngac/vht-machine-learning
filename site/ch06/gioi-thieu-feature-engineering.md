---
title: "Chương 6: Giới thiệu về feature engineering"
description: "Chương 6: Giới thiệu về feature engineering — trích chọn đặc trưng, mô hình train/test, bag of words, transfer learning, chuẩn hoá."
---

# Chương 6: Giới thiệu về feature engineering

## 6.1 Giới thiệu {#gioi-thieu}

Mỗi *điểm dữ liệu* trong các bài toán machine learning thường được biểu diễn bằng một vector được gọi là *vector đặc trưng* (*feature vector*)[^1]. Hơn nữa, trong cùng một bài toán, các feature vector của tất cả các điểm thường có kích thước như nhau. Điều này là *cần thiết* vì các phép toán trong mô hình (cộng, nhân ma trận, vector) yêu cầu đầu vào có cùng kích thước. Khi đó, *toàn bộ* dữ liệu có thể được lưu trong một ma trận mà mỗi hàng hoặc mỗi cột là feature vector của một điểm dữ liệu. Tuy nhiên, trên thực tế, dữ liệu thường ở dạng *thô* (*raw data*) với kích thước khác nhau. Hoặc thậm chí khi kích thước của các điểm là như nhau, việc *lựa chọn*, *tính toán* đặc trưng nào *phù hợp* cho mỗi bài toán là *nhiệm vụ quan trọng* trước tiên cần được giải quyết.

Với các bài toán *thị giác máy tính* (*computer vision*), các bức ảnh thường là các ma trận hoặc *tensor* với kích thước khác nhau. Trong bài toán nhận dạng vật thể trong ảnh, đôi khi ta cần làm thêm một bước nữa là *xác định vị trí vật thể* (*object detection*), tức là *tìm* các *khung chứa vật thể* cần dự đoán. Ví dụ, trong bài toán nhận dạng khuôn mặt, ta cần *tìm* được vị trí các khuôn mặt trong ảnh và *cắt ra* các khuôn mặt đó trước khi làm các bước tiếp theo. Ngay cả khi đã xác định được các khung chứa các khuôn mặt, ta vẫn phải làm rất nhiều việc vì hình ảnh của khuôn mặt còn phụ thuộc vào góc chụp, ánh sáng, v.v. và rất nhiều yếu tố khác nữa.

Các bài toán *xử lý ngôn ngữ tự nhiên* (*natural language processing–NLP*) cũng có khó khăn tương tự khi *độ dài* của các văn bản là khác nhau, thậm chí có những từ rất *hiếm gặp* hoặc không có trong từ điển. Cũng có khi *thêm* một vài từ vào văn bản mà *nội dung* của văn bản *không đổi* hoặc *hoàn toàn* mang nghĩa *ngược lại*. Hoặc cùng là một câu nói nhưng *tốc độ*, *âm giọng* của mỗi người là khác nhau, tại các *thời điểm* khác nhau là khác nhau.

Khi làm việc với các bài toán machine learning *thực tế*, *nhìn chung* chúng ta chỉ có được dữ liệu thô chưa qua *chỉnh sửa*, *chọn lọc*. Ngoài ra, chúng ta có thể phải tìm cách *loại ra* những dữ liệu *nhiễu*, và để đưa dữ liệu thô với kích thước, hay *số chiều* khác nhau về cùng một *chuẩn* (cùng là các vector hoặc ma trận). Dữ liệu *chuẩn* mới này phải *đảm bảo* *giữ được* những *thông tin đặc trưng* cho dữ liệu thô ban đầu. Không những thế, *tùy vào* từng bài toán, ta cần *thiết kế* những *phép biến đổi* để có những đặc trưng *phù hợp*. Quá trình *quan trọng* này được gọi là *trích chọn đặc trưng* (*feature engineering* hay *feature extraction*).

Xin trích một câu nói (xin không dịch) của Andrew Ng[^2]:

> *Coming up with features is difficult, time-consuming, requires expert knowledge. "Applied machine learning" is basically feature engineering.*

Để có *cái nhìn tổng quan*, trong *mục tiếp theo*, bước feature engineering này sẽ được đặt trong một *bức tranh lớn hơn*.

## 6.2 Mô hình chung cho các bài toán Machine Learning {#mo-hinh-chung}

*Phần lớn* các mô hình machine learning có thể được *minh hoạ* trong <FigRef figs="6.1">Hình 6.1</FigRef>. Có hai bước (*phase*) lớn trong mỗi bài toán machine learning là bước *huấn luyện* (*training phase*) và bước *kiểm thử* (*test phase*). Bước huấn luyện sẽ chỉ dùng dữ liệu huấn luyện, bước kiểm thử sẽ chỉ dùng dữ liệu trong tập kiểm thử[^3].

<figure id="fig-6-1">
  <img src="/figures/ch06/fig-6-1.jpg" alt="Hình 6.1 Mô hình training phase và test phase">
  <figcaption><strong>Hình 6.1:</strong> Mô hình thường gặp trong các bài toán machine learning.</figcaption>
</figure>

### 6.2.1 Training phase

Có hai *khối* có *nền màu lục* cần được *thiết kế*:

Khối thứ nhất, ***Feature Extraction***, có nhiệm vụ *tạo ra* một vector đặc trưng cho mỗi điểm dữ liệu đầu vào. Vector đặc trưng này thường có *kích thước* như nhau, *bất kể* dữ liệu đầu vào có kích thước như thế nào.

*Đầu vào* của khối Feature Extraction có thể là các *yếu tố* sau:

- *Dữ liệu thô ban đầu* (*raw training input*). Dữ liệu thô *bao gồm* *tất cả* các thông tin ta *biết* về dữ liệu. Ví dụ: dữ liệu thô của một ảnh là *giá trị* của từng pixel; của một văn bản là từng từ, từng câu; của một file âm thanh là một *đoạn tín hiệu*; với bài toán *dự báo* thời tiết, dữ liệu thô là thông tin về *hướng gió*, *nhiệt độ*, *độ ẩm*, v.v. Dữ liệu thô này thường không ở dạng vector và không có *số chiều* như nhau. Thậm chí có thể có số chiều như nhau nhưng số chiều *quá lớn*, *chẳng hạn* một bức ảnh màu $1000 \times 1000$ pixel sẽ có số pixel đã là $3 \times 10^6$ (ảnh màu thường có ba channel: red, green, blue–RGB). Đây là một *con số* *quá lớn*, không lợi cho *lưu trữ* và *tính toán*.

- ***output của training set***. Trong các bài toán unsupervised learning, ta không *biết* *output* nên *hiển nhiên* sẽ không có *giá trị* này. Trong các bài toán supervised learning, *có khi* dữ liệu này cũng không được *sử dụng*. Ví dụ, nếu *raw input* đã có cùng *số chiều* rồi nhưng số chiều *quá lớn*, ta muốn *giảm* số chiều của nó thì cách *đơn giản nhất* là *chiếu* vector đó *xuống* một *không gian* có số chiều *nhỏ hơn* bằng cách *lấy* một ma trận *ngẫu nhiên* *nhân* với nó vào *bên trái*. Ma trận này thường là ma trận *béo*, tức có *số hàng* ít hơn *số cột*, để *đảm bảo* số chiều *thu được* *nhỏ hơn* số chiều *ban đầu*. *Việc làm* này mặc dù làm *mất đi* *thông tin*, trong nhiều *trường hợp* vẫn *mang lại* *hiệu quả* vì đã *giảm* được *lượng tính toán* ở phần sau. *Đôi khi* *ma trận chiếu* không phải là ngẫu nhiên mà có thể được *học* *dựa trên* *toàn bộ* dữ liệu thô ban đầu. Trong nhiều *trường hợp* khác, dữ liệu *output* của tập huấn luyện cũng được *sử dụng* để *tạo ra* *bộ trích chọn đặc trưng*. Trong bài toán classification, việc *giữ lại* nhiều thông tin không quan trọng bằng việc *giữ lại* các thông tin *có ích* cho bài toán. Ví dụ, *giả sử* dữ liệu thô là các hình vuông và hình tam giác có màu đỏ và xanh. Trong bài toán phân loại đa giác, nếu các nhãn là *tam giác* và *vuông*, ta không *quan tâm* tới màu sắc mà chỉ *quan tâm* tới số cạnh của đa giác. *Ngược lại*, trong bài toán phân loại màu, các nhãn là *xanh* và *đỏ*, ta không *quan tâm* tới số cạnh mà chỉ *quan tâm* đến màu sắc.

- ***Prior knowledge about data***: Các thông tin *khác* đã *biết* về loại dữ liệu (ngoài những thông tin về *raw input* và *output*).

Sau khi các *tham số mô hình* của bộ feature extraction được *thiết kế*, dữ liệu thô ban đầu được *đưa qua* và *tạo ra* các vector đặc trưng *tương ứng* được gọi là *extracted feature*. Những *extracted feature* này sẽ được *đưa vào* *huấn luyện* các *thuật toán chính* như classification, regression, clustering, v.v. trong *khối màu lục* phía sau.

<CalloutBox type="note">

Trong một số thuật toán *cao cấp* hơn, việc *xây dựng* bộ trích chọn đặc trưng và các thuật toán chính (classification, clustering, v.v.) có thể được *thực hiện* *cùng lúc* với nhau thay vì *từng bước* như trên. Các mô hình đó có *tên gọi chung* là *end-to-end*. Với *sự phát triển* của deep learning trong những năm *gần đây*, người ta *cho rằng* các hệ thống *end-to-end* (*từ đầu đến cuối*) *mang lại* kết quả *tốt hơn* *nhờ vào* việc hai khối phía trên được *huấn luyện* *cùng nhau*, *bổ trợ* lẫn nhau cùng *hướng tới* *mục đích cuối cùng*. *Thực tế* cho thấy, các phương pháp *state-of-the-art* (các phương pháp *hiệu quả nhất*) thường là các mô hình *end-to-end*.

</CalloutBox>

### 6.2.2 Testing phase

Khi có dữ liệu thô *mới*, ta *sử dụng* bộ trích chọn đặc trưng đã *tìm được* ở trên để *tạo ra* vector đặc trưng *ứng với* dữ liệu thô đó. Vector đặc trưng này được *đưa vào* *thuật toán chính* đã *tìm được* để *đưa ra* *quyết định*.

## 6.3 Một số ví dụ về Feature Engineering {#vi-du-feature-engineering}

### 6.3.1 Trực tiếp lấy dữ liệu thô

*Xét* một bài toán phân loại các bức *ảnh xám* mà mỗi bức ảnh đã có kích thước *cố định* là $m \times n$ pixel. Cách *đơn giản nhất* để *tạo ra* vector đặc trưng cho bức ảnh này là *kéo dài* ma trận các pixel thành một vector có $mn$ phần tử, hay đặc trưng. Khi đó, *giá trị* mỗi đặc trưng sẽ là một giá trị của một pixel trong bức ảnh ban đầu, *thứ tự* không *quan trọng*. Kỹ thuật này còn được gọi là *vector hoá* (*vectorization*).

*Việc làm* *đơn giản* này đã *làm mất* *thông tin về không gian* (*spatial information*) giữa các điểm ảnh vì các pixel *gần nhau* theo *phương ngang* trong bức ảnh ban đầu có thể không còn *gần nhau* trong vector đặc trưng *mới* nữa. Tuy nhiên, trong nhiều *trường hợp*, kỹ thuật này vẫn *mang lại* kết quả *khả quan*.

### 6.3.2 Lựa chọn đặc trưng

*Giả sử* rằng các điểm dữ liệu có số đặc trưng khác nhau (do *kích thước* dữ liệu khác nhau hay do một số đặc trưng mà điểm dữ liệu này có nhưng điểm dữ liệu kia lại không *thu thập* được), và *số lượng* đặc trưng là *cực lớn*. Chúng ta cần *chọn* ra một *số lượng* *nhỏ hơn* các đặc trưng *phù hợp* với bài toán.

### 6.3.3 Giảm chiều dữ liệu

Một phương pháp khác thường được dùng là *làm giảm số chiều dữ liệu* (*dimensionality reduction*) để *giảm* *bộ nhớ* và *khối lượng tính toán*. Việc *giảm* số chiều này có thể được *thực hiện* bằng *nhiều cách*, trong đó *chiếu ngẫu nhiên* (*random projection*) là cách *đơn giản nhất*. Trong phương pháp này, một *ma trận chiếu* (*projection matrix*) *ngẫu nhiên* được *chọn*, thường là một ma trận *béo*–*số cột* nhiều hơn *số hàng*, để *nhân* vào *bên trái* của từng vector đặc trưng *ban đầu* để được các vector đặc trưng có số chiều *thấp hơn*. Cụ thể, *giả sử* vector đặc trưng ban đầu là $\mathbf{x}_0 \in \mathbb{R}^D$, nếu ta *chọn* một ma trận chiếu $\mathbf{P} \in \mathbb{R}^{d \times D}$ với $d \ll D$, vector mới $\mathbf{x}_1 = \mathbf{P}\mathbf{x}_0 \in \mathbb{R}^d$ có số chiều nhỏ hơn số chiều của vector $\mathbf{x}_0$ ban đầu.

Việc *chọn* một ma trận chiếu *ngẫu nhiên* *đôi khi* *mang lại* kết quả *tệ* *không mong muốn* vì thông tin có thể bị *mất đi* *quá nhiều*. Một phương pháp được *sử dụng* nhiều để *tối thiểu* *lượng thông tin* *mất đi* có tên là principal component analysis sẽ được *trình bày* trong Chương 21.

**Lưu ý:** Feature engineering không *nhất thiết* phải *làm giảm* số chiều dữ liệu, *đôi khi* vector đặc trưng có thể có kích thước *lớn hơn* dữ liệu thô ban đầu.

### 6.3.4 Bag of words

Chúng ta hẳn đã *tự đặt ra* các *câu hỏi*: với một văn bản, vector đặc trưng sẽ có *dạng* như thế nào? *Làm sao* *đưa* các từ, các câu, đoạn văn ở dạng *text* trong các văn bản về một vector mà mỗi phần tử là một *số*?

Có một kỹ thuật rất *phổ biến* trong *xử lý văn bản* có tên là *túi đựng từ* (*bag of words–BoW*).

*Bắt đầu* bằng ví dụ phân loại *tin nhắn rác*. Ta *thấy* rằng nếu một tin có *chứa* các từ *khuyến mại*, *giảm giá*, *trúng thưởng*, *miễn phí*, *quà tặng*, *tri ân*, v.v., *nhiều khả năng* đó là một *tin nhắn rác*. Từ đó, phương pháp *đầu tiên* có thể *nghĩ tới* là *đếm* xem trong tin đó có *bao nhiêu* từ *thuộc vào* các từ trên, nếu *số lượng* này nhiều hơn một *ngưỡng* nào đó thì ta *quyết định* đó là tin rác. (*Tất nhiên* bài toán *thực tế* *phức tạp* hơn nhiều khi các từ có thể được *viết* dưới dạng *không dấu*, hoặc bị *cố tình* viết *sai chính tả*, hoặc dùng *ngôn ngữ teen*). Với các loại văn bản khác nhau, *lượng từ* *liên quan* tới từng *chủ đề* cũng khác nhau. Từ đó có thể *dựa vào* *số lượng* các từ trong từng loại để *tạo* các vector đặc trưng cho từng văn bản.

Xin *lấy* một ví dụ về hai văn bản *đơn giản* sau đây[^4]:

```text
(1) "John likes to watch movies. Mary likes movies too."
```

và

```text
(2) "John also likes to watch football games."
```

*Dựa trên* hai văn bản này, ta có *danh sách* các từ được *sử dụng*, được gọi là *từ điển* (*dictionary* hoặc *codebook*) với *mười từ* như sau:

```text
["John", "likes", "to", "watch", "movies", "also", "football", "games", "Mary", "too"]
```

Với mỗi văn bản, ta sẽ *tạo ra* một vector đặc trưng có *số chiều* bằng 10, mỗi *phần tử* *đại diện* cho số từ *tương ứng* *xuất hiện* trong văn bản đó. Với hai văn bản trên, ta sẽ có hai vector đặc trưng

```text
(1) [1, 2, 1, 1, 2, 0, 0, 0, 1, 1]
(2) [1, 1, 1, 1, 0, 1, 1, 1, 0, 0]
```

Văn bản (1) có 1 từ `"John"`, 2 từ `"likes"`, 0 từ `"also"`, 0 từ `"football"`, v.v. nên ta *thu được* vector *tương ứng* như trên.

Có một vài *điều* cần *lưu ý* trong BoW:

- Với những *ứng dụng* *thực tế*, *từ điển* có *nhiều hơn* mười từ rất nhiều, có thể *đến* cả *triệu*, như vậy vector đặc trưng *thu được* sẽ *rất dài*. Một văn bản *chỉ có* một câu, và một *tiểu thuyết* *nghìn trang* đều được *biểu diễn* bằng các vector có *kích thước* như nhau.

- Có *rất nhiều* từ trong từ điển không *xuất hiện* trong một văn bản. Như vậy các vector đặc trưng *thu được* thường có *rất nhiều* *phần tử* *bằng không*. Các vector có *nhiều* phần tử bằng không được gọi là *vector thưa* (*sparse vector*). Để việc *lưu trữ* được *hiệu quả* hơn, ta không *lưu* cả vector đó mà chỉ *lưu* *vị trí* của các phần tử *khác 0* và *giá trị* *tương ứng*. *Chú ý* rằng nếu có *hơn một nửa* số phần tử *khác không*, việc làm này lại *phản tác dụng*. Tuy nhiên, *trường hợp* này ít *xảy ra* vì *hiếm* có văn bản nào lại *chứa* *tới* một nửa từ điển.

- Ta *xử lý* các từ *hiếm gặp* không *nằm trong* từ điển như thế nào? Một kỹ thuật thường được *dùng* là *thêm* phần tử `<Unknown>` vào trong từ điển. *Mọi* từ không có trong từ điển đều được *coi* là `<Unknown>`. *Lúc này*, *kích thước* của vector đặc trưng sẽ *tăng lên* một.

- Tuy nhiên, những từ *hiếm* *đôi khi* lại *mang* những thông tin *quan trọng nhất* mà chỉ loại văn bản đó có. Đây là một *nhược điểm* của BoW. Có một phương pháp cải tiến giúp *khắc phục* nhược điểm này có tên là *term frequency-inverse document frequency* (TF-IDF) [SWY75] *dùng* để *xác định* *tầm quan trọng* của một từ trong một văn bản *dựa trên* *toàn bộ* văn bản trong *cơ sở dữ liệu*[^5].

- *Nhược điểm lớn nhất* của BoW là nó không *mang* thông tin về *thứ tự* của các từ, cũng như sự *liên kết* giữa các câu, các đoạn văn trong văn bản. *Thứ tự* của các từ trong văn bản thường *mang* thông tin *quan trọng*. Ví dụ, ba câu sau đây: "Em yêu anh không?", "Em không yêu anh", và "Không, (nhưng) anh yêu em" khi được *trích chọn đặc trưng* bằng BoW sẽ *cho ra* ba vector *giống hệt nhau*, mặc dù *ý nghĩa* *khác hẳn nhau*.

### 6.3.5 Bag of words trong computer vision

Bag of words cũng được *áp dụng* trong computer vision cho các bức ảnh với cách *định nghĩa* từ và từ điển khác. *Xét* các ví dụ sau:

**Ví dụ 1:** Có hai class ảnh, một class là ảnh các *khu rừng*, một class là ảnh các *sa mạc*. *Giả sử* ta *biết* rằng một bức ảnh chỉ *thuộc* một trong hai *loại* này, việc phân loại một bức ảnh là rừng hay sa mạc một cách *trực quan* nhất là *dựa vào* *màu sắc*. Màu *xanh lục* *nhiều* thì là rừng, màu *đỏ* và *vàng* *nhiều* thì là sa mạc. Vậy chúng ta có thể có một *mô hình* *đơn giản* để *trích chọn đặc trưng* như sau:

- Với một bức ảnh, *chuẩn bị* một vector $\mathbf{x}$ có *số chiều* bằng 3, *đại diện* cho ba màu xanh lục ($x_1$), đỏ ($x_2$), và vàng ($x_3$).

- Với mỗi điểm ảnh trong bức ảnh đó, *xem* nó *gần với* màu xanh, đỏ hay vàng *nhất* *dựa trên* *giá trị* của pixel đó. Nếu nó *gần* điểm xanh nhất, *tăng* $x_1$ *lên một*; *gần* đỏ nhất, *tăng* $x_2$ *lên một*; *gần* vàng nhất, *tăng* $x_3$ *lên một*.

- Sau khi *xem xét* *tất cả* các điểm ảnh, *dù cho* bức ảnh có *kích thước* thế nào, ta vẫn *thu được* một vector có kích thước bằng ba, mỗi phần tử *thể hiện* việc có *bao nhiêu* pixel trong bức ảnh có màu *tương ứng*. Vector *cuối* này còn được gọi là *histogram vector* của bức ảnh tương ứng với ba màu xanh, đỏ, vàng. Vector này có thể *coi là* một đặc trưng *tốt* trong bài toán *phân lớp* ảnh rừng hay sa mạc.

**Ví dụ 2:** Trên *thực tế*, các bài toán *xử lý ảnh* không *đơn giản* như Ví dụ 1 trên đây. Mắt người thực ra *nhạy* với các *đường nét*, *hình dáng* hơn là màu sắc. Chúng ta có thể *nhận biết* được một bức ảnh có *cây* hay không *ngay cả khi* bức ảnh đó không có màu. Vì vậy, *xem xét* giá trị từng điểm ảnh một không *mang lại* kết quả *khả quan* vì *lượng thông tin* về đường nét bị *mất* *quá nhiều*.

Có một *giải pháp* là *thay vì* *xem xét* một điểm ảnh, ta xem xét một *vùng hình chữ nhật* nhỏ trong ảnh, vùng này còn được gọi là *patch*. Các patch này nên *đủ lớn* để có thể *chứa được* các *bộ phận* có thể *mô tả* được *vật thể* trong ảnh. Ví dụ với *mặt người*, các patch nên *đủ lớn* để *chứa được* các phần của *khuôn mặt* như *mắt, mũi, miệng* như trong <FigRef figs="6.2">Hình 6.2</FigRef>.

<figure id="fig-6-2">
  <img src="/figures/ch06/fig-6-2.jpg" alt="Hình 6.2 Bag of words cho ảnh chứa mặt người">
  <figcaption><strong>Hình 6.2:</strong> Bag of words cho ảnh chứa mặt người (Nguồn: <em>Bag of visual words model: recognizing object categories</em> (<a href="https://goo.gl/EN2oSM">https://goo.gl/EN2oSM</a>)).</figcaption>
</figure>

Tương tự thế, với ảnh là *ô tô*, các patch *thu được* có thể là *bánh xe*, *khung xe*, *cửa xe*, v.v. trên <FigRef figs="6.3">Hình 6.3</FigRef>, *hàng trên bên phải*.

<figure id="fig-6-3">
  <img src="/figures/ch06/fig-6-3.jpg" alt="Hình 6.3 Bag of Words cho ảnh xe hơi">
  <figcaption><strong>Hình 6.3:</strong> Bag of Words cho ảnh xe hơi (Nguồn: B. Leibe).</figcaption>
</figure>

Một *câu hỏi* được *đặt ra* là, trong *xử lý văn bản*, hai từ được *coi là* *như nhau* nếu nó được *biểu diễn* bởi các *ký tự* *giống nhau*. Vậy trong *xử lý ảnh*, hai patch được *coi là* *như nhau* khi nào? Khi *mọi* pixel trong hai patch có *giá trị* *bằng nhau* sao?

*Câu trả lời* là không. *Xác suất* để hai patch *giống hệt nhau* *từng pixel* là *rất thấp* vì có thể một *phần* của *vật thể* trong một patch bị *lệch đi* vài pixel *so với* *phần* đó trong patch kia; hoặc phần vật thể trong patch bị *méo*, hoặc có *độ sáng* khác nhau, mặc dù *mắt người* vẫn *nhìn thấy* hai patch đó *rất giống nhau*. Vậy thì hai patch được *coi là* *như nhau* khi nào? Và *từ điển* ở đây được *định nghĩa* như thế nào?

*Câu trả lời* *ngắn* cho câu hỏi này là hai patch được coi là *gần giống nhau* nếu *khoảng cách Euclid* giữa hai vector *tạo bởi* hai patch đó là *nhỏ*. *Từ điển* sẽ có *số từ* do ta *tự chọn*. *Số từ* trong từ điển càng cao thì độ *sai lệch* càng ít, nhưng sẽ *nặng* về *tính toán* hơn.

Cụ thể hơn chúng ta có thể *áp dụng* một phương pháp *phân nhóm* đơn giản là K-means clustering (xem Chương 10). Với *rất nhiều* patch *thu được*, *giả sử* ta muốn *xây dựng* một từ điển với *chỉ khoảng* 1000 từ. Ta có thể *dùng* K-means clustering để *phân* *toàn bộ* các patch thành 1000 *nhóm* (*bag*) khác nhau. Mỗi nhóm *gồm* các patch *gần giống nhau* và được *mô tả* bằng *trung bình cộng* của *tất cả* các patch trong nhóm đó (xem <FigRef figs="6.3">Hình 6.3</FigRef> *hàng dưới*). Với một ảnh *bất kỳ*, ta *trích ra* các patch từ ảnh đó, *tìm xem* mỗi patch *gần với* nhóm nào *nhất* trong 1000 nhóm *tìm được* ở trên và *quyết định* patch này *thuộc* nhóm đó. Cuối cùng, ta sẽ *thu được* một vector đặc trưng có *kích thước* bằng 1000 mà mỗi *phần tử* là *số lượng* các patch trong ảnh *rơi vào* nhóm *tương ứng*.

## 6.4 Transfer Learning cho bài toán phân loại ảnh {#transfer-learning}

(*Giả sử rằng bạn đọc đã có kiến thức nhất định về deep neural network.*)

Ngoài BoW, các phương pháp thường được *sử dụng* để *xây dựng* feature vector cho ảnh là *scale invariant feature transform–SIFT* [Low99], *speeded-up robust features–SURF* [BTVG06], *histogram of oriented gradients–HOG* [DT05], *local binary pattern–LBP* [Low99], v.v. Các *bộ phân lớp* thường được sử dụng là *multi-class SVM* (Chương 29), *softmax regression* (Chương 15), *sparse coding* và *discriminative dictionary learning* [WYG+09, VMM+16, VM17], *random forest* [LW+02], v.v.

Các feature *được tạo* bởi các phương pháp *nêu trên* thường được gọi là các feature được tạo *thủ công* (*hand-crafted feature*) vì chúng *chủ yếu* *dựa trên* các *quan sát* về *đặc tính riêng* của ảnh. Các phương pháp này cho *kết quả* khá *ấn tượng* trong một số *trường hợp*. Tuy nhiên, chúng vẫn còn nhiều *hạn chế* vì quá trình *tìm ra* các feature và các *classifier* *phù hợp* vẫn là *riêng biệt*.

Những năm *gần đây*, deep learning *phát triển* *cực nhanh* *dựa trên* lượng dữ liệu huấn luyện *khổng lồ* và *khả năng tính toán* *ngày càng* được *cải tiến* của các máy tính. Các kết quả cho bài toán phân loại ảnh *ngày càng* được *nâng cao*. Bộ *cơ sở dữ liệu* thường được *dùng nhất* là ImageNet (<https://www.image-net.org>) 1.2 *triệu* ảnh cho 1000 class khác nhau. *Rất nhiều* các mô hình deep learning đã *giành chiến thắng* trong các *cuộc thi* *ImageNet large scale visual recognition challenge–ILSVRC*: AlexNet [KSH12], ZFNet [ZF14], GoogLeNet [SLJ+15], ResNet [HZRS16], VGG [SZ14]. *Nhìn chung*, các mô hình này là các *neural network* với *rất nhiều* layer (xem Chương 16). Các layer *phía trước* thường là các *convolutional layer*. Layer *cuối cùng* là một *fully connected layer* và thường là một *softmax regression* (xem <FigRef figs="6.4">Hình 6.4</FigRef>). *Số lượng* *unit* ở layer cuối cùng *bằng với* số lượng class (với ImageNet là 1000). Vì vậy *output* ở layer *gần cuối cùng* (*second to last layer*) có thể được *coi là* feature vector và *softmax regression* *chính là* *classifier* được *sử dụng*.

<figure id="fig-6-4">
  <img src="/figures/ch06/fig-6-4.jpg" alt="Hình 6.4 Mô hình classification dùng Deep Learning">
  <figcaption><strong>Hình 6.4:</strong> Mô hình chung cho các bài toán classification sử dụng Deep Learning. Layer cuối cùng thường là một Fully Connected Layer và thường là một Softmax Regression.</figcaption>
</figure>

*Chính nhờ* việc các feature và classifier được *huấn luyện* *cùng nhau* *thông qua* việc *tối ưu* các *hệ số* trong deep network *khiến cho* các mô hình này *đạt* kết quả tốt. Tuy nhiên, những mô hình này đều *bao gồm* *rất nhiều* layer và các *trọng số*. Việc *huấn luyện* *dựa trên* 1.2M bức ảnh của ImageNet cũng *tốn* *rất nhiều* *thời gian* (2-3 tuần).

Với các bài toán *dựa trên* tập dữ liệu *khác* với *ít* dữ liệu hơn, ta có thể không cần *xây dựng* lại network và *huấn luyện* nó *từ đầu*. *Thay vào đó*, ta có thể *sử dụng* các mô hình đã được *huấn luyện* *nêu trên*, và sử dụng một vài *kỹ thuật* khác để *giải quyết* bài toán. *Phương pháp* *sử dụng* các mô hình *có sẵn* như thế này được gọi là *transfer learning*.

*Như đã đề cập*, *toàn bộ* các layer *trừ* *output layer* có thể được *coi là* một *feature extractor*. *Dựa trên* *nhận xét* rằng các bức ảnh đều có những *đặc tính* *giống nhau* nào đó, với cơ sở dữ liệu khác, ta cũng có thể *sử dụng* phần feature extractor này để *tạo ra* các feature vector. Sau đó, ta *thay* output layer cũng bằng một softmax regression, multi-class SVM (với *số lượng* unit *phù hợp*) hoặc các classifier *phổ biến* khác. *Cách làm* này có thể *tăng* *độ chính xác* *phân lớp* lên *đáng kể* so với việc *sử dụng* các *hand-crafted features*.

*Hướng tiếp cận* *thứ hai* là *sử dụng* các mô hình đã được *huấn luyện* và cho *cập nhật* một vài layer cuối *dựa trên* dữ liệu *mới* thêm một vài *vòng lặp*. Kỹ thuật này được gọi là *tinh chỉnh* (*fine-tuning*). Việc này được *dựa trên* *quan sát* rằng những layer *đầu* trong deep network thường *giúp* *trích xuất* những *đặc tính chung* của ảnh (các *cạnh*, còn được gọi là *low-level feature*), các layer *cuối* thường *mang* những *đặc trưng riêng* của cơ sở dữ liệu (CSDL) (và được gọi là *high-level feature*). Vì vậy, việc *huấn luyện* các layer cuối *mang* nhiều *giá trị* hơn.

*Dựa trên* *kích thước* và *độ tương quan* giữa CSDL mới và CSDL gốc (*chủ yếu* là ImageNet), có một vài *quy tắc* để *huấn luyện* network mới như sau[^6]:

- CSDL mới là nhỏ và tương tự như CSDL gốc. Vì CSDL mới nhỏ, việc *tiếp tục* *huấn luyện* mô hình có thể dễ *dẫn đến* *hiện tượng* overfitting (Chương 8). Cũng vì hai CSDL là *tương tự nhau*, ta *dự đoán* rằng các high-level feature của chúng là *tương tự nhau*. Vì vậy, ta không cần *huấn luyện* lại network mà chỉ cần huấn luyện một *classifier* *dựa trên* feature vector ở *đầu ra* ở layer *gần cuối*.

- CSDL mới là lớn và tương tự như CSDL gốc. Vì CSDL này lớn, overfitting *ít* có *khả năng* *xảy ra* hơn, ta có thể *huấn luyện* mô hình thêm một vài *vòng lặp*. Việc *huấn luyện* có thể được *thực hiện* trên *toàn bộ* hoặc *chỉ* một vài layer cuối.

- CSDL mới là nhỏ và rất khác với CSDL gốc. Vì CSDL này nhỏ, *tốt hơn hết* là *dùng* các classifier *đơn giản* để *tránh* overfitting. Nếu *muốn* *huấn luyện* thêm, ta cũng chỉ *nên* *thực hiện* trên các layer cuối. Hoặc sử dụng một *kỹ thuật* khác là *coi* *đầu ra* của một layer *xa* layer cuối hơn (*xa hơn* layer gần cuối) làm các feature vector.

- CSDL mới là lớn và rất khác CSDL gốc. *Thực tế* cho thấy, *sử dụng* các network *sẵn có* trên CSDL mới vẫn *hữu ích*. Trong *trường hợp* này, ta vẫn có thể *sử dụng* các network sẵn có như là *điểm khởi tạo* của network mới, không *nên* *huấn luyện* network mới *từ đầu*.

Có một *điểm đáng chú ý* nữa là khi *tiếp tục* *huấn luyện* các network này, ta chỉ *nên* *chọn* *learning rate* *nhỏ* để các *hệ số* *mới* không *đi quá xa* *so với* các hệ số đã được *huấn luyện* ở các mô hình trước.

## 6.5 Chuẩn hoá vector đặc trưng {#chuan-hoa}

Các điểm dữ liệu đôi khi được *đo đạc* với những *đơn vị* khác nhau, *mét và feet* *chẳng hạn*. Hoặc có hai *thành phần* (của vector dữ liệu) *chênh lệch* nhau *quá lớn*, một thành phần có *khoảng giá trị* từ 0 đến 1000, thành phần kia chỉ có *khoảng giá trị* từ 0 đến 1 *chẳng hạn*. *Lúc này*, chúng ta cần *chuẩn hóa* dữ liệu trước khi *thực hiện* các *bước tiếp theo*.

**Chú ý:** việc *chuẩn hóa* này chỉ được *thực hiện* khi vector dữ liệu đã có *cùng chiều*.

Một vài *phương pháp* *chuẩn hóa* *thường dùng*:

### 6.5.1 Rescaling

*Phương pháp* *đơn giản nhất* là *đưa* *tất cả* các đặc trưng về cùng một *khoảng*, *chẳng hạn* $[0, 1]$ hoặc $[-1, 1]$ *tùy thuộc* vào *ứng dụng*. Nếu *muốn* *đưa* đặc trưng thứ $i$ của một vector đặc trưng $\mathbf{x}$ về *khoảng* $[0, 1]$, *công thức* sẽ là:

$$x_i' = \frac{x_i - \min(x_i)}{\max(x_i) - \min(x_i)}$$

*trong đó* $x_i$ và $x_i'$ *lần lượt* là *giá trị* đặc trưng *ban đầu* và *giá trị* đặc trưng *sau khi* được *chuẩn hóa*. $\min(x_i), \max(x_i)$ là giá trị *nhỏ nhất* và *lớn nhất* của đặc trưng thứ $i$ *xét trên* *toàn bộ* các điểm dữ liệu của tập huấn luyện.

### 6.5.2 Standardization

Một phương pháp *khác* cũng thường được *sử dụng* là *giả sử* mỗi đặc trưng đều có *phân phối chuẩn* với *kỳ vọng* là 0 và *phương sai* là 1. Khi đó, *công thức* *chuẩn hóa* sẽ là

$$x_i' = \frac{x_i - \bar{x}_i}{\sigma_i}$$

với $\bar{x}_i, \sigma_i$ *lần lượt* là *kỳ vọng* và *độ lệch chuẩn* (*standard deviation*) của đặc trưng đó *xét trên* *toàn bộ* dữ liệu huấn luyện.

### 6.5.3 Scaling to unit length

Một *lựa chọn* khác cũng được *sử dụng* *rộng rãi* là *chuẩn hóa* các *thành phần* của mỗi vector dữ liệu *sao cho* *toàn bộ* vector có *độ dài Euclid* *bằng một*. *Việc này* có thể được *thực hiện* bằng cách *chia* mỗi vector đặc trưng cho $\ell_2$ *norm* của nó:

$$\mathbf{x}' = \frac{\mathbf{x}}{\lVert\mathbf{x}\rVert_2}$$

## 6.6 Đọc thêm {#doc-them}

1. G. Csurka *et al.*, *Visual categorization with bags of keypoints*. Workshop on statistical learning in computer vision, ECCV. Vol. 1. No. 1-22. 2004 [CDF+04].

2. S. Lazebnik *et al.*, *Beyond bags of features: Spatial pyramid matching for recognizing natural scene categories*, CVPR 2006 [LSP06].

3. *Preprocessing data, scikit learn* (<https://goo.gl/gkCuUp>).

[^1]: Trong các hệ thống deep learning, một bức ảnh hai chiều có thể được trực tiếp đưa vào hệ thống mà không cần qua nhiều bước feature engineering. Cuốn sách này chỉ làm việc với các đặc trưng ở dạng vector cột.

[^2]: *Feature Engineering*– Wikipedia (<https://goo.gl/v4e21T>)

[^3]: Trước khi đánh giá một mô hình trên tập kiểm thử, ta cần đảm bảo rằng mô hình đó đã làm việc tốt trên tập huấn luyện.

[^4]: *Bag of words*–Wikipedia (<https://goo.gl/rBtZqx>)

[^5]: *5 Algorithms Every Web Developer Can Use and Understand*, section 5 (<https://goo.gl/LJW3H1>).

[^6]: *Transfer Learning, CS231n* (<https://goo.gl/VN1g7F>)
