---
title: "Chương 5: Các khái niệm cơ bản"
description: "Chương 5: Các khái niệm cơ bản — nhiệm vụ, phép đánh giá, kinh nghiệm, học có/không/bán giám sát, học củng cố, hàm mất mát."
---

# Chương 5: Các khái niệm cơ bản

Nội dung của chương này được tham khảo chủ yếu từ Mục 5.1 trong cuốn sách *Deep learning* (Goodfellow, 2016).

Một thuật toán machine learning là một thuật toán có khả năng *học tập* từ dữ liệu. Vậy thực sự *học tập* ở đây có nghĩa như thế nào? Theo Mitchell trong cuốn *Machine Learning* [M+97], Mục 1.1, thì "A computer program is said to **learn** from *experience* E with respect to some *tasks* T and *performance measure* P, if its performance at tasks in T, as measured by P, improves with experience E. "

Tạm dịch:

<CalloutBox type="definition" title="Định nghĩa 5.1: Học (chương trình máy tính)">

Một chương trình máy tính được gọi là **học** từ *kinh nghiệm* E để hoàn thành *nhiệm vụ* T, với *hiệu quả* được đo bằng *phép đánh giá* P, nếu *hiệu quả* của nó khi thực hiện *nhiệm vụ* T, khi được đánh giá bởi P, *cải thiện* theo *kinh nghiệm* E.

</CalloutBox>

Trong chương này, chúng ta sẽ đi vào từng khái niệm *task*, *performance measure*, và *experience* thông qua các ví dụ.

## 5.1 Nhiệm vụ, $T$ {#nhiem-vu}

Các *nhiệm vụ* trong machine learning thường được mô tả thông qua việc một hệ thống machine learning xử lý một *điểm dữ liệu* (*data point*) như thế nào. Trong bài toán phân loại ảnh, mỗi ảnh là một điểm dữ liệu. Trong bài toán phân nhóm khách hàng, mỗi khách hàng là một điểm dữ liệu. Trong bài toán xác định một tin nhắn có là rác hay không, mỗi tin nhắn là một điểm dữ liệu. Mỗi điểm dữ liệu bao gồm nhiều *đặc trưng* (*feature*) khác nhau, mỗi feature thường được biểu diễn dưới dạng một con số. Chúng ta thường biểu diễn một điểm dữ liệu như một vector[^1] $\mathbf{x} \in \mathbb{R}^d$ trong đó mỗi phần tử $x_i$ là một đặc trưng, vector này thường được gọi là *vector đặc trưng* (*feature vector*). Ví dụ, trong một bức ảnh, mỗi giá trị của một điểm ảnh có thể coi là một đặc trưng, vector chứa toàn bộ giá trị các pixel của ảnh có thể coi là một vector đặc trưng. Chương 6 sẽ bàn sâu thêm về vector đặc trưng của dữ liệu.

Rất nhiều *nhiệm vụ* phức tạp có thể được giải quyết bằng machine learning. Dưới đây là một trong những bài toán phổ biến nhất của machine learning.

### 5.1.1 Classification

**Classification**, hay *phân loại*, *phân lớp*. Đây là một trong những bài toán được nghiên cứu nhiều nhất trong machine learning. Trong bài toán này, chương trình sẽ được yêu cầu chỉ ra *nhãn*, hay *lớp* (*label*) của một điểm dữ liệu. Nhãn này thường là một phần tử trong một tập hợp có $C$ phần tử khác nhau. Mỗi phần tử trong tập hợp này được gọi là một *lớp* (*class*), và thường được đánh số từ 1 đến $C$. Để giải bài toán này, ta thường phải xây dựng một hàm số $f : \mathbb{R}^d \to \{1, 2, \dots, C\}$. Khi $y = f(\mathbf{x})$, mô hình gán cho một điểm dữ liệu được mô tả bởi vector đặc trưng $\mathbf{x}$ một nhãn được xác định bởi số $y$.

**Ví dụ:** trong nhận dạng chữ số viết tay, ta có ảnh của hàng nghìn ví dụ của mỗi chữ số được viết bởi nhiều người khác nhau. Các bức ảnh này cùng với nhãn của chúng được đưa vào một thuật toán machine learning. Sau khi thuật toán này *học* được một mô hình, tức một hàm số mà đầu vào là một bức ảnh và đầu ra là một chữ số, khi nhận được một bức ảnh mới mà mô hình **chưa nhìn thấy bao giờ**, nó sẽ dự đoán bức ảnh đó chứa chữ số nào. Ví dụ này khá *giống* với cách học của con người khi còn nhỏ. Ta đưa *bảng chữ cái* cho một đứa trẻ và chỉ cho chúng đây là chữ A, đây là chữ B. Sau một vài lần được dạy thì trẻ có thể nhận biết được đâu là chữ A, đâu là chữ B mà chúng chưa nhìn thấy bao giờ.

Có một biến thể nhỏ ở đầu ra của hàm số $f(\mathbf{x})$ khi đầu ra không phải là một số mà là một vector $\mathbf{y} \in \mathbb{R}^C$ trong đó $y_c$ chỉ ra xác suất để điểm dữ liệu $\mathbf{x}$ rơi vào lớp thứ $c$. Lớp được chọn cuối cùng là lớp có xác suất rơi vào là cao nhất. Việc sử dụng xác suất này đôi khi rất quan trọng, nó giúp chỉ ra *độ chắc chắn* (*confidence*) của mô hình. Nếu xác suất cao nhất là cao hơn nhiều so với các xác suất còn lại, ta nói mô hình có độ chắc chắn là cao khi phân lớp điểm dữ liệu $\mathbf{x}$. *Ngược lại*, nếu độ chênh lệch giữa xác suất cao nhất và các xác suất tiếp theo là nhỏ, thì khả năng mô hình đã phân loại nhầm là cao hơn.

### 5.1.2 Regression

Nếu nhãn không được chia thành các nhóm mà là các giá trị thực (có thể vô hạn) thì bài toán được gọi là *hồi quy*, một số tài liệu gọi là *tiên lượng* (*regression*). Trong bài toán này, ta cần xây dựng một hàm số $f : \mathbb{R}^d \to \mathbb{R}$.

**Ví dụ 1:** Ước lượng một căn nhà rộng $x$ m², có $y$ phòng ngủ và cách trung tâm thành phố $z$ km sẽ có giá khoảng bao nhiêu?

**Ví dụ 2:** Microsoft có một ứng dụng dự đoán giới tính và tuổi dựa trên khuôn mặt (<http://how-old.net/>). Phần dự đoán giới tính có thể được coi là một thuật toán classification, phần dự đoán tuổi có thể coi là một thuật toán regression. Chú ý rằng phần dự đoán tuổi cũng có thể coi là classification nếu ta coi tuổi là một số nguyên dương không lớn hơn 150, chúng ta sẽ có 150 class (lớp) khác nhau.

Bài toán regression có thể *mở rộng* ra việc dự đoán *nhiều đầu ra cùng một lúc*, khi đó, hàm cần tìm sẽ là $f : \mathbb{R}^d \to \mathbb{R}^m$. Một ví dụ là bài toán *single image super resolution*, ở đó, hệ thống cần tạo ra một bức ảnh có độ phân giải cao dựa trên một ảnh có độ phân giải thấp hơn. Khi đó, việc dự đoán giá trị của các pixel trong ảnh đầu ra là một bài toán regression với nhiều đầu ra.

### 5.1.3 Machine translation

Trong bài toán này, đầu vào là một câu, đoạn, hay bài văn trong một ngôn ngữ, và chương trình máy tính được yêu cầu chuyển đổi nó sang một ngôn ngữ khác. Lời giải cho bài toán này gần đây đã có nhiều bước phát triển vượt bậc dựa trên các thuật toán deep learning.

### 5.1.4 Clustering

*Clustering* là bài toán *phân nhóm* toàn bộ dữ liệu $\mathcal{X}$ thành các nhóm nhỏ dựa trên sự *liên quan* giữa các dữ liệu trong mỗi nhóm.

**Ví dụ:** phân nhóm khách hàng dựa trên hành vi mua hàng. Điều này cũng *giống* như việc ta *đưa* cho một đứa trẻ rất nhiều *mảnh ghép* với các hình thù và màu sắc khác nhau, ví dụ tam giác, vuông, tròn với màu xanh và đỏ, sau đó yêu cầu trẻ phân chúng thành từng nhóm. Mặc dù không cho trẻ biết mảnh nào tương ứng với hình nào hoặc màu nào, nhiều khả năng chúng vẫn có thể phân loại các *mảnh ghép* theo màu hoặc *hình dạng*.

### 5.1.5 Completion

*Completion* là bài toán *điền* những giá trị còn thiếu của một điểm dữ liệu. Trong nhiều bài toán thực tế, việc *thu thập* toàn bộ thông tin của một điểm dữ liệu, ví dụ khách hàng, là không khả thi. Nhiệm vụ của bài toán này là dựa trên *mối tương quan* giữa các điểm dữ liệu để dự đoán những giá trị còn thiếu. Các *hệ thống khuyến nghị* (*recommendation system*) là một ví dụ điển hình của loại này.

Bạn đọc có thể *đọc thêm* về các bài toán *xếp hạng* (*ranking*), *thu thập thông tin* (*information retrieval*), *giảm nhiễu* (*denoising*), v.v.

## 5.2 Phép đánh giá, $P$ {#phep-danh-gia}

Để *kiểm tra* năng lực của một thuật toán machine learning, chúng ta cần phải *thiết kế* các phép đánh giá có thể *đo đạc* được kết quả.

Thông thường, khi thực hiện một thuật toán machine learning, dữ liệu sẽ được *chia thành* hai phần *riêng biệt*: *tập huấn luyện* (*training set*) và *tập kiểm thử* (*test set*). Tập huấn luyện sẽ được dùng để tìm các tham số mô hình. Tập kiểm thử được dùng để đánh giá năng lực của mô hình tìm được. Có một điểm cần *lưu ý* rằng khi tìm các tham số mô hình, ta chỉ được dùng các thông tin trong tập huấn luyện. Việc đánh giá có thể được áp dụng lên cả hai tập hợp. Muốn mô hình thực hiện tốt trên tập kiểm thử thì nó trước hết phải hoạt động tốt trên tập huấn luyện.

**Lưu ý:** Ranh giới giữa tập huấn luyện và tập kiểm thử đôi khi không rõ ràng. Các thuật toán thực tế liên tục được *cập nhật* dựa trên dữ liệu mới thêm vào, các thuật toán này được gọi là *online learning* hoặc *online training*. Phần dữ liệu mới này ban đầu không được hệ thống *sử dụng* để *xây dựng* mô hình, nhưng về sau có thể được mô hình *sử dụng* để *cải tiến*. *Ngược* với *online learning* là *offline learning*, ở đó hệ thống *xây dựng* mô hình *một lần* dựa trên một tập chính là tập huấn luyện. Các điểm dữ liệu không được dùng trong quá trình *xây dựng* hệ thống được coi là tập kiểm thử. Trong cuốn sách này, khi không đề cập gì thêm, các thuật toán được *ngầm hiểu* là *offline learning*, trong đó *training set* là tập hợp được dùng để *xây dựng* mô hình ban đầu, *test set* là tập hợp được dùng để *đánh giá* hiệu quả của mô hình được xây dựng đó.

## 5.3 Kinh nghiệm, $E$ {#kinh-nghiem}

Việc *huấn luyện* các mô hình machine learning có thể coi là việc cho chúng *trải nghiệm* trên các *tập dữ liệu* (*dataset*)–chính là *training set*. Các tập dữ liệu khác nhau sẽ cho các mô hình các *trải nghiệm* khác nhau. Chất lượng của các tập dữ liệu này cũng ảnh hưởng tới hiệu năng của mô hình.

Dựa trên *tính chất* của các tập dữ liệu, các thuật toán machine learning có thể *phân loại* thành hai nhóm chính là *học không giám sát* (*unsupervised learning*) và *học có giám sát* (*supervised learning*).

**Supervised learning** là thuật toán dự đoán đầu ra của một hoặc nhiều dữ liệu mới dựa trên các cặp (*đầu vào, đầu ra*) đã biết từ trước. Supervised learning là nhóm phổ biến nhất trong các thuật toán machine learning.

Một cách *toán học*, supervised learning là khi chúng ta có một tập hợp biến đầu vào $\mathcal{X} = \{\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_N\}$ và một tập hợp đầu ra tương ứng $\mathcal{Y} = \{\mathbf{y}_1, \mathbf{y}_2, \dots, \mathbf{y}_N\}$, trong đó $\mathbf{x}_i, \mathbf{y}_i$ là các vector. Các cặp dữ liệu biết trước $(\mathbf{x}_i, \mathbf{y}_i) \in \mathcal{X} \times \mathcal{Y}$ tạo nên tập huấn luyện. Từ tập huấn luyện này, chúng ta cần *tạo ra* một hàm số *ánh xạ* mỗi phần tử từ tập $\mathcal{X}$ sang một phần tử (xấp xỉ) tương ứng của tập $\mathcal{Y}$:

$$\mathbf{y}_i \approx f(\mathbf{x}_i), \forall i = 1, 2, \dots, N$$

Mục đích là *xấp xỉ* hàm số $f$ thật tốt để khi có một dữ liệu $\mathbf{x}$ mới, chúng ta có thể tính được nhãn tương ứng của nó $\mathbf{y} = f(\mathbf{x})$.

*Ngược lại*, trong **unsupervised learning**, chúng ta không biết được kết quả đầu ra mà chỉ biết các vector đặc trưng của dữ liệu đầu vào. Các thuật toán unsupervised learning sẽ *dựa vào* *cấu trúc* của dữ liệu để *thực hiện* một *công việc* nào đó, ví dụ như *phân nhóm* hoặc *giảm số chiều của dữ liệu* (*dimensionality reduction*). Một cách *toán học*, unsupervised learning là khi chúng ta *chỉ có* dữ liệu đầu vào $\mathcal{X}$ mà không biết đầu ra $\mathcal{Y}$ tương ứng.

Không *giống* như trong supervised learning, chúng ta không biết *câu trả lời chính xác* cho mỗi dữ liệu đầu vào trong unsupervised learning. *Giống* như khi ta *học*, ta chỉ được *đưa* cho một *chữ cái* mà không nói đó là chữ A hay chữ B. Cụm từ *không giám sát*, hay *không ai chỉ bảo* (*unsupervised*) được đặt tên theo nghĩa này.

Từ *góc độ xác suất thống kê*, unsupervised learning *trải nghiệm* qua rất nhiều ví dụ (các điểm dữ liệu) $\mathbf{x}$ và *cố gắng* *học* phân phối xác suất $p(\mathbf{x})$, hoặc các *tính chất* của phân phối của dữ liệu một cách *trực tiếp* hoặc *gián tiếp*. Trong khi đó, supervised learning *quan sát* các ví dụ $\mathbf{x}$ và các kết quả tương ứng $\mathbf{y}$, sau đó *cố gắng* *học* cách *dự đoán* $\mathbf{y}$ từ $\mathbf{x}$ thông qua việc *đánh giá* xác suất có điều kiện $p(\mathbf{y} \mid \mathbf{x})$. Xác suất này có thể *diễn đạt bằng lời* là biết rằng một điểm dữ liệu có vector đặc trưng là $\mathbf{x}$, xác suất để đầu ra của nó bằng $\mathbf{y}$ là bao nhiêu.

Ranh giới giữa unsupervised learning và supervised learning đôi khi là không rõ ràng. Thông thường, người ta thường *coi* các bài classification, regression là supervised learning, các bài clustering hay *density estimation* (*ước lượng một phân phối*) là unsupervised learning.

Có những bài toán mà dữ liệu được dùng để *huấn luyện* bao gồm cả những dữ liệu *có nhãn* và chưa được *gán nhãn*. Các bài toán khi chúng ta có một *lượng lớn* dữ liệu $\mathcal{X}$ nhưng chỉ một phần trong chúng được gán nhãn được gọi là *học bán giám sát*, hay **semi-supervised learning**. Những bài toán thuộc nhóm này nằm giữa hai nhóm được nêu bên trên.

Một *ví dụ điển hình* của nhóm này là chỉ có một phần ảnh hoặc văn bản được *gán nhãn* (ví dụ bức ảnh về người, động vật hoặc các văn bản khoa học, chính trị) và *phần lớn* các bức ảnh/văn bản khác chưa được gán nhãn được *thu thập* từ internet. *Thực tế* cho thấy rất nhiều các bài toán machine learning *thuộc* vào nhóm này vì việc *thu thập* dữ liệu *có nhãn* tốn rất nhiều thời gian và có *chi phí* cao. Rất nhiều loại dữ liệu, ví dụ như ảnh y học, thậm chí cần phải có *chuyên gia* mới gán nhãn được. *Ngược lại*, dữ liệu chưa *có nhãn* có thể được *thu thập* với *chi phí* thấp từ internet.

Có những thuật toán machine learning không luôn trải nghiệm trên một tập dữ liệu cố định. Ví dụ, *học củng cố* (**reinforcement learning**) trải nghiệm *trực tiếp* với môi trường xung quanh, liên tục *nhận* phản hồi từ môi trường để tự cải thiện hành vi của hệ thống trong các môi trường mới. Các ví dụ điển hình của reinforcement learning là việc huấn luyện cho xe tự lái dựa vào ảnh nhận từ camera và điều khiển tay lái cũng như tốc độ của xe. Reinforcement learning hiện nay chủ yếu được áp dụng vào các trò chơi, khi mà máy tính có thể mô phỏng được các trạng thái của môi trường và huấn luyện thuật toán thông qua rất nhiều vòng lặp.

**Ví dụ 1:** AlphaGo gần đây *nổi tiếng* với việc *chơi* cờ vây *thắng* cả con người (<https://goo.gl/PzKcvP>). Cờ vây được xem là có *độ phức tạp cực kỳ cao*[^2] với *tổng số nước đi* là *xấp xỉ* $10^{761}$, so với cờ vua là $10^{120}$ và *tổng số nguyên tử* trong toàn vũ trụ là *khoảng* $10^{80}$!! Hệ thống phải *chọn* ra một *đường đi nước bước* *tối ưu* trong số hàng nhiều *tỉ tỉ* lựa chọn, và *tất nhiên*, việc *thử* tất cả các lựa chọn là *không khả thi*. *Về cơ bản*, AlphaGo bao gồm các thuật toán thuộc cả supervised learning và reinforcement learning. Trong phần supervised learning, dữ liệu từ các *ván cờ* do con người chơi với nhau được *đưa vào* để *huấn luyện*. Tuy nhiên, *mục đích cuối cùng* của AlphaGo không phải là *chơi* như con người mà phải *thậm chí* *thắng* cả con người. Vì vậy, sau khi *học* xong các *ván cờ* của con người, AlphaGo tự *chơi* với chính nó với hàng triệu *ván chơi* để *tìm ra* các *nước đi mới* *tối ưu* hơn. Thuật toán trong phần tự chơi này được *xếp* vào loại reinforcement learning.

Gần đây, Google DeepMind đã *tiến thêm một bước đáng kể* với AlphaGo Zero. Hệ thống này *thậm chí* không cần *học* từ các *ván cờ* của con người. Nó có thể tự *chơi* với chính mình để *tìm ra* các *chiến thuật* *tối ưu*. Sau 40 ngày được *huấn luyện*, nó đã *thắng* *tất cả* các con người và hệ thống khác, *bao gồm* AlphaGo[^3].

**Ví dụ 2:** Huấn luyện cho máy tính chơi game Mario[^4]. Đây là một chương trình *thú vị* dạy máy tính *chơi* game Mario. Game này *đơn giản* hơn cờ vây vì tại một thời điểm, người chơi chỉ phải *bấm* một *số lượng nhỏ* các nút (*di chuyển, nhảy, bắn đạn*) hoặc không cần *bấm* nút nào. *Đồng thời*, *phản ứng* của máy cũng *đơn giản* hơn và *lặp lại* ở mỗi lần chơi (tại thời điểm cụ thể sẽ *xuất hiện* một *chướng ngại vật* *cố định* ở một vị trí *cố định*). Đầu vào của thuật toán là *sơ đồ* của màn hình tại thời điểm hiện tại, nhiệm vụ của thuật toán là với đầu vào đó, *tổ hợp phím* nào nên được *bấm*. Việc *huấn luyện* này được dựa trên *điểm số* cho việc *di chuyển* được *bao xa* trong thời gian *bao lâu* trong game, *càng xa và càng nhanh* thì được *điểm thưởng* càng cao (*điểm thưởng* này không phải là điểm của trò chơi mà là điểm do chính người lập trình *tạo ra*). Thông qua huấn luyện, thuật toán sẽ *tìm ra* một cách *tối đa hoá* số điểm trên, qua đó đạt được *mục đích cuối cùng* là *cứu công chúa*.

Reinforcement learning là một *lĩnh vực* *thú vị* trong machine learning. *Rất tiếc*, reinforcement learning *nằm ngoài* *phạm vi* của cuốn sách này.

## 5.4 Hàm mất mát và tham số mô hình {#ham-mat-mat}

Mỗi mô hình machine learning được *mô tả* bởi các *tham số mô hình* (*model parameters*). *Công việc* của một thuật toán machine learning là *đi tìm* các tham số mô hình *phù hợp* với mỗi bài toán. Việc *đi tìm* các tham số mô hình có *liên quan mật thiết* đến các phép đánh giá. *Mục đích* của chúng ta là *đi tìm* các tham số mô hình sao cho các phép đánh giá cho kết quả *tốt nhất*. Trong bài toán classification, kết quả tốt có thể được *hiểu* là ít điểm dữ liệu bị *phân lớp sai* nhất. Trong bài toán regression, kết quả tốt là khi sự *sai lệch* giữa đầu ra *dự đoán* và đầu ra *thực sự* là *ít nhất*.

*Quan hệ* giữa một phép đánh giá và các tham số mô hình thường được *mô tả* *thông qua* một hàm số được gọi là *hàm mất mát* (*loss function*, hay *cost function*). Hàm mất mát này thường có giá trị nhỏ khi phép đánh giá cho kết quả tốt và *ngược lại*. Việc *đi tìm* các tham số mô hình sao cho phép đánh giá *trả về* kết quả tốt *tương đương* với việc *tối thiểu* hàm mất mát. Như vậy, việc *xây dựng* một mô hình machine learning chính là việc *đi giải* một bài toán *tối ưu*. Quá trình đó có thể được coi là quá trình *learning* của *machine*.

Tập hợp các tham số mô hình thường được *ký hiệu* bằng $\theta$, hàm mất mát của mô hình thường được *ký hiệu* là $\mathcal{L}(\theta)$ hoặc $J(\theta)$. Bài toán *tối thiểu* hàm mất mát để *tìm* tham số mô hình thường được *viết* dưới dạng:

$$\theta^* = \argmin_{\theta} \mathcal{L}(\theta) \tag{5.1}$$

*ký hiệu* $\argmin_{\theta} \mathcal{L}(\theta)$ được *hiểu* là *giá trị* của $\theta$ để hàm số $\mathcal{L}(\theta)$ *đạt* giá trị *nhỏ nhất*. Khi *sử dụng* argmin, chúng ta phải *chỉ rõ* nó được *thực hiện* theo các *biến số* nào bằng cách *ghi* các biến số *ở dưới* min (ở đây là $\theta$). Nếu hàm số *chỉ có* một biến số, ta có thể *bỏ qua* biến số đó dưới min. Tuy nhiên, biến số nên được *ghi* *rõ ràng* để *giảm thiểu* sự *nhầm lẫn*. argmax cũng được *sử dụng* một cách *tương tự* khi ta cần *tìm* *giá trị* của các biến số để một hàm số *đạt* giá trị lớn nhất.

Một hàm số $\mathcal{L}(\theta)$ *bất kỳ* có thể có rất nhiều giá trị của $\theta$ để nó đạt giá trị nhỏ nhất, hoặc cũng có thể nó không *chặn dưới*. Thậm chí, việc *tìm* giá trị *nhỏ nhất* của một hàm số đôi khi là *không khả thi*. Trong machine learning cũng như nhiều bài toán *tối ưu* *thực tế*, việc *chỉ cần* *tìm ra* một *bộ tham số* $\theta$ *làm cho* hàm mất mát *đạt* giá trị nhỏ nhất, hoặc *thậm chí* đạt một giá trị *cực tiểu*[^5], thường *mang lại* các kết quả *khả quan*.

Để hiểu rõ bản chất của các thuật toán machine learning, việc nắm vững các kỹ thuật tối ưu cơ bản là rất quan trọng. Cuốn sách này có nhiều chương cung cấp các kiến thức cần thiết cho tối ưu, bao gồm tối ưu không ràng buộc (Chương 12) và tối ưu có ràng buộc (xem Phần VII).

Trong các chương tiếp theo của cuốn sách này, chúng ta sẽ dần làm quen với các thành phần cơ bản của một hệ thống machine learning.

[^1]: Có những loại dữ liệu không được biểu diễn dưới dạng một vector mà có thể là một ma trận–khi giữ nguyên một bức ảnh trong không gian hai chiều, hoặc một *tensor*–*mảng nhiều chiều*–khi xem các bức ảnh với nhiều channel khác nhau. Trong cuốn sách này, chúng ta chỉ xét các điểm dữ liệu dưới dạng vector, hoặc *vector hoá* (*vectorization*) các điểm dữ liệu nhiều chiều.

[^2]: Google DeepMind's AlphaGo: How it works (<https://goo.gl/nDNcCy>).

[^3]: AlphaGo Zero: Learning from scratch (<https://goo.gl/xtDjoF>).

[^4]: MarI/O - Machine Learning for Video Games (<https://goo.gl/QekkRz>)

[^5]: Lưu ý rằng cực tiểu trong toán học không có nghĩa là nhỏ nhất.
