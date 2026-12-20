---
title: "Chương 0: Lời tác giả"
description: "Chương 0: Lời tác giả — mục đích, hướng tiếp cận, đối tượng, bố cục sách và bảng các ký hiệu."
---

# Chương 0: Lời tác giả

Những năm gần đây, trí tuệ nhân tạo (*artificial intelligence*–AI) nổi lên như một bằng chứng của cuộc cách mạng công nghiệp lần thứ tư (1–động cơ hơi nước, 2–năng lượng điện, 3–công nghệ thông tin). Trí tuệ nhân tạo đã và đang trở thành thành phần cốt lõi trong các hệ thống công nghệ cao. Nó đã len lỏi vào hầu hết các lĩnh vực trong đời sống mà có thể chúng ta không nhận ra. Xe tự hành của Google và Tesla, hệ thống tự tag khuôn mặt trong ảnh của Facebook; trợ lý ảo Siri của Apple, hệ thống gợi ý sản phẩm của Amazon, hệ thống gợi ý phim của Netflix, hệ thống dịch đa ngôn ngữ Google Translate, máy chơi cờ vây AlphaGo và gần đây là AlphaGo Zero của Google DeepMind, v.v., chỉ là một vài ứng dụng nổi bật trong vô vàn những ứng dụng của trí tuệ nhân tạo.

Học máy (*machine learning*–ML) là một tập con của trí tuệ nhân tạo. Nó là một lĩnh vực nhỏ trong khoa học máy tính, có khả năng tự học hỏi dựa trên dữ liệu được đưa vào mà không cần phải được lập trình cụ thể (*Machine Learning is the subfield of computer science, that "gives computers the ability to learn without being explicitly programmed"–Wikipedia*).

Những năm gần đây, sự phát triển của các hệ thống tính toán cùng với lượng dữ liệu khổng lồ được thu thập bởi các hãng công nghệ lớn đã giúp machine learning tiến thêm một bước dài. Một lĩnh vực mới được ra đời được gọi là học sâu (*deep learning*–DL). Deep learning đã giúp máy tính thực thi những việc tưởng chừng như không thể vào mười năm trước: phân loại cả ngàn vật thể khác nhau trong các bức ảnh, tự tạo chú thích cho ảnh, bắt chước giọng nói và chữ viết của con người, giao tiếp với con người, chuyển đổi ngôn ngữ, hay thậm chí cả sáng tác văn thơ hay âm nhạc<a href="#fn-ch00-1" id="fnref-ch00-1"><sup>1</sup></a>.

<CalloutBox type="note" title="Mối quan hệ AI-ML-DL">

Deep learning là một tập con của machine learning. Machine learning là một tập con của artificial intelligence (xem <FigRef figs="0.1">Hình 0.1</FigRef>).

</CalloutBox>

<figure id="fig-0-1">
  <img src="/figures/ch00/fig-0-1.jpg" alt="Hình 0.1 Mối quan hệ giữa AI, machine learning và deep learning">
  <figcaption><strong>Hình 0.1</strong> Mối quan hệ giữa artificial intelligence, machine learning, và deep learning (Nguồn <em>What's the Difference Between Artificial Intelligence, Machine Learning, and Deep Learning?</em> – <a href="https://goo.gl/NNwGCi">https://goo.gl/NNwGCi</a>).</figcaption>
</figure>

<p id="fn-ch00-1"><sup>1</sup> Đọc thêm: <em>8 Inspirational Applications of Deep Learning</em> (<a href="https://goo.gl/Ds3rRy">https://goo.gl/Ds3rRy</a>) <a href="#fnref-ch00-1">↩</a></p>

## 0.1 Mục đích của cuốn sách {#muc-dich}

Những phát triển thần kỳ của trí tuệ nhân tạo dẫn đến nhu cầu cao về nhân lực những ngành khoa học dữ liệu, machine learning, và các ngành liên quan trên toàn thế giới cũng như ở Việt Nam trong những năm sắp tới. Đó cũng là động lực để tôi bắt đầu viết blog Machine Learning cơ bản (<https://machinelearningcoban.com>) từ đầu năm 2017. Tính tới thời điểm tôi viết những dòng này, trang blog đã có hơn 650 ngàn lượt ghé thăm. Facebook page Machine Learning cơ bản (<https://goo.gl/wyUEjr>) của blog cũng đã có hơn 10 nghìn lượt likes, Forum Machine Learning cơ bản (<https://goo.gl/gDPTKX>) có gần 8 nghìn thành viên. Trong quá trình viết blog và duy trì các trang Facebook, tôi nhận được rất nhiều những ủng hộ của bạn đọc về tinh thần cũng như vật chất. Ngoài ra, rất nhiều bạn đọc đã khuyến khích tôi tổng hợp những kiến thức trên blog lại thành một cuốn sách cho cộng đồng những người làm machine learning sử dụng tiếng Việt. Những sự ủng hộ và lời động viên đó là động lực lớn cho tôi bắt tay vào thực hiện và hoàn thành cuốn sách này.

Lĩnh vực machine learning và deep learning là cực kỳ rộng lớn và có nhiều nhánh nhỏ. Để đi sâu vào từng nhánh, một cuốn sách chắc chắn không thể bao quát được mọi vấn đề. Mục đích chính của cuốn sách này là cung cấp cho các bạn những khái niệm, kỹ thuật chung và các thuật toán cơ bản nhất của machine learning. Từ đó, bạn đọc muốn đi sâu vào từng vấn đề cụ thể có thể tìm đọc thêm các tài liệu, cuốn sách, và khoá học liên quan.

Hãy luôn nhớ rằng **đơn giản trước hết**. Khi bắt tay vào giải quyết một bài toán machine learning hay bất cứ bài toán nào, chúng ta nên bắt đầu từ những thuật toán đơn giản nhất. Không nên nghĩ rằng chỉ có những thuật toán phức tạp mới có thể giải quyết được vấn đề. Những thuật toán phức tạp thường yêu cầu độ tính toán cao và nhạy cảm với cách chọn các tham số đầu vào. Thêm vào đó, những thuật toán đơn giản giúp chúng ta sớm có một mô hình tổng quát cho mỗi bài toán. Kết quả của các thuật toán đơn giản, thường được gọi là *baseline*, cũng giúp chúng ta có cái nhìn ban đầu về sự phức tạp của mỗi bài toán. Việc cải thiện kết quả sẽ được dần thực hiện ở các bước sau. Cuốn sách này sẽ giúp các bạn có những cái nhìn đầu tiên và các hướng giải quyết cho các bài toán machine learning. Để có các sản phẩm thực tiễn, chúng ta sẽ phải học hỏi và thực hành thêm rất nhiều.

## 0.2 Hướng tiếp cận của cuốn sách {#huong-tiep-can}

Để giải quyết mỗi bài toán machine learning, chúng ta cần chọn một mô hình phù hợp. Mô hình này được mô tả bởi bộ các tham số, có thể lên tới cả triệu tham số, mà chúng ta cần đi tìm. Thông thường, bộ các tham số này được tìm bằng cách giải một bài toán tối ưu.

Khi viết về các thuật toán machine learning, tôi sẽ *bắt đầu bằng những ý tưởng trực quan*, theo sau bởi một mô hình toán học mô tả ý tưởng đó. Các tham số mô hình được tìm bằng cách tối ưu mô hình toán học đó. Các suy luận toán học và các ví dụ mẫu trên Python ở cuối mỗi bài sẽ giúp bạn đọc hiểu rõ hơn về nguồn gốc, ý nghĩa, và cách sử dụng mỗi thuật toán. Xen kẽ giữa các phần về các thuật toán machine learning, tôi cũng sẽ giới thiệu các kỹ thuật tối ưu cơ bản, với hy vọng giúp bạn đọc hiểu rõ hơn về bản chất của vấn đề.

## 0.3 Đối tượng của cuốn sách {#doi-tuong}

Cuốn sách được thực hiện hướng đến nhiều nhóm độc giả khác nhau. Nếu bạn không thực sự muốn đi sâu vào phần toán, bạn vẫn có thể tham khảo source code và cách sử dụng các thư viện. Nhưng để sử dụng các thư viện một cách hiệu quả, bạn cũng cần hiểu nguồn gốc của mô hình và ý nghĩa của các tham số. Nếu bạn thực sự muốn tìm hiểu nguồn gốc, ý nghĩa của các thuật toán, bạn có thể học được nhiều điều từ cách xây dựng và tối ưu các mô hình. Phần tổng hợp các kiến thức toán cần thiết trong Phần I sẽ là một nguồn tham khảo súc tích bất cứ khi nào bạn có thắc mắc về các dẫn giải toán học trong sách<a href="#fn-ch00-2" id="fnref-ch00-2"><sup>2</sup></a>. Phần VII được dành riêng để nói về tối ưu lồi–một mảng rất quan trọng trong tối ưu, phù hợp với các bạn thực sự muốn đi sâu thêm về tối ưu.

Rất nhiều hình vẽ trong cuốn sách được vẽ dưới dạng vector graphics (độ phân giải rất cao), có thể được dùng trong các bài giảng hoặc thuyết trình. Các kiến thức trong sách cũng được sắp xếp theo thứ tự từ dễ đến khó, vì vậy cuốn sách cũng được hy vọng là một cuốn giáo trình cho các khoá học machine learning tiếng Việt.

Các dẫn giải toán học được xây dựng phù hợp với chương trình toán phổ thông và đại học ở Việt Nam. Các từ khoá khi được dịch sang tiếng Việt đều dựa trên những tài liệu tôi được học trong nhiều năm học toán tại Việt Nam. Các thuật ngữ tiếng Anh cũng thường xuyên được sử dụng, với hy vọng giúp bạn đọc dần làm quen với các tài liệu tiếng Anh, và giúp các bạn học đại học ở nước ngoài có thể tiếp cận. Phần cuối cùng của sách có mục Index các thuật ngữ quan trọng bằng tiếng Anh và nghĩa tiếng Việt đi kèm nếu tôi tìm được cách dịch phù hợp.

<p id="fn-ch00-2"><sup>2</sup> Bạn đọc chưa quen với nhiều khái niệm toán học trong phần này có thể đọc từ Phần II và quay lại bất cứ khi nào bạn gặp khó khăn. <a href="#fnref-ch00-2">↩</a></p>

## 0.4 Yêu cầu về kiến thức {#yeu-cau-kien-thuc}

Để có thể bắt đầu đọc cuốn sách này, bạn cần có một kiến thức nhất định về đại số tuyến tính, giải tích ma trận, xác suất thống kê, và kỹ năng lập trình.

Phần I của cuốn sách ôn tập lại các kiến thức toán quan trọng cho machine learning. Bất cứ khi nào bạn đọc gặp khó khăn về toán, bạn được khuyến khích đọc lại các chương trong phần này.

Ngôn ngữ lập trình được sử dụng trong cuốn sách là Python. Lý do tôi sử dụng ngôn ngữ này vì đây là một ngôn ngữ lập trình miễn phí, có thể được cài đặt dễ dàng trên các nền tảng hệ điều hành khác nhau. Quan trọng hơn, có rất nhiều các thư viện hỗ trợ machine learning cũng như deep learning được viết cho Python. Có hai thư viện python chính thường được sử dụng trong cuốn sách là numpy và scikit-learn. Numpy (<http://www.numpy.org/>) là một thư viện phổ biến giúp xử lý các phép toán liên quan đến các mảng nhiều chiều, với các hàm gần gũi với đại số tuyến tính. Nếu bạn đọc chưa quen thuộc với numpy, bạn có thể tham gia một khoá học ngắn miễn phí trên trang web kèm theo cuốn sách này (<https://fundaml.com>). Bạn sẽ được làm quen với cách xử lý các mảng nhiều chiều với nhiều ví dụ và bài tập thực hành trực tiếp trên trình duyệt. Các kỹ thuật xử lý mảng trong cuốn sách này đều được đề cập tại đây. Scikit-learn, hay sklearn, (<http://scikit-learn.org/>) là một thư viện chứa rất nhiều các thuật toán machine learning cơ bản và rất dễ sử dụng. Tài liệu của scikit-learn cũng là một nguồn chất lượng cho các bạn làm machine learning. Scikit-learn sẽ được dùng trong cuốn sách như một cách kiểm chứng lại các kết quả mà chúng ta thực hiện dựa trên suy luận toán học cũng như lập trình thông qua numpy.

Tất nhiên, các thư viện machine learning hiện nay rất phổ biến và có những bạn có thể tạo ra sản phẩm bằng cách chỉ sử dụng những thư viện này mà không cần nhiều kiến thức toán. Tuy nhiên, cuốn sách này không hướng tới việc sử dụng các thư viện sẵn có mà không hiểu bản chất đằng sau của chúng. Việc sử dụng các thư viện cũng yêu cầu những kiến thức nhất định về việc lựa chọn và điều chỉnh tham số mô hình.

## 0.5 Source code đi kèm {#source-code}

Toàn bộ source code trong cuốn sách có thể được tìm thấy tại <https://github.com/tiepvupsu/ebookML_src>. Các file có đuôi `.ipynb` là các file chứa code (Jupyter notebook). Các file có đuôi `.pdf`, `.png` là các hình tạo được từ file `.ipynb`.

## 0.6 Bố cục của cuốn sách {#bo-cuc}

Cuốn sách này được chia thành 8 phần và sẽ tiếp tục được cập nhật:

Phần I ôn tập lại cho bạn đọc những kiến thức quan trọng trong đại số tuyến tính, giải tích ma trận, xác suất, và hai phương pháp phổ biến trong việc ước lượng tham số cho các mô hình machine learning thống kê.

Phần II giới thiệu các khái niệm cơ bản trong machine learning, kỹ thuật xây dựng vector đặc trưng cho dữ liệu, một mô hình machine learning cơ bản–linear regression, và một hiện tượng cần tránh khi xây dựng các mô hình machine learning.

Phần III giúp các bạn làm quen với các mô hình machine learning rất trực quan, không yêu cầu nhiều kiến thức toán phức tạp. Qua đây, bạn đọc sẽ có cái nhìn đầu tiên về việc xây dựng các mô hình machine learning.

Phần IV đề cập tới một lớp các thuật toán machine learning phổ biến nhất–neural networks, là nền tảng cho các mô hình deep learning phức tạp hiện nay. Phần này cũng giới thiệu một kỹ thuật cơ bản và hữu dụng trong việc giải quyết các bài toán tối ưu không ràng buộc.

Phần V giới thiệu về các kỹ thuật thường dùng trong các hệ thống khuyến nghị sản phẩm.

Phần VI giới thiệu các kỹ thuật giảm chiều dữ liệu.

Phần VII mang lại cho các bạn một cái nhìn bao quát hơn về tối ưu, đặc biệt là tối ưu lồi. Các bài toán tối ưu lồi có ràng buộc cũng được giới thiệu trong phần này.

Phần VIII giới thiệu các thuật toán phân lớp dựa trên ý tưởng của support vector machine.

## 0.7 Các lưu ý về ký hiệu {#ky-hieu}

Các ký hiệu toán học trong sách được mô tả ở [Bảng 0.1](#bang-0-1) và đầu Chương 1. Các khung với font chữ có chiều rộng các ký tự như nhau được dùng để chứa các đoạn source code.

```text
text in a box with constant width represents source codes.
```

Các đoạn ký tự với `constant width, deep red,`, `'string, dark green'` được dùng để chỉ các biến, hàm số, chuỗi, v.v., trong các đoạn code.

<CalloutBox type="note" title="Đóng khung và in nghiêng">

Các khái niệm, định nghĩa, định lý, và lưu ý quan trọng được đóng khung và in nghiêng. Ký tự phân cách giữa phần nguyên và phần thập phân của các số thực là dấu chấm, `'.'`, thay vì dấu phẩy, `','`, như trong các tài liệu tiếng Việt khác. Cách làm này thống nhất với các tài liệu tiếng Anh và các ngôn ngữ lập trình.

</CalloutBox>

## 0.8 Tham khảo thêm {#tham-khao-them}

Có rất nhiều những cuốn sách, khoá học, website hay về machine learning cũng như deep learning, trong đó, có một số mà tôi muốn đặc biệt nhấn mạnh:

### 0.8.1 Khoá học

1. Khóa học *Machine Learning* của Andrew Ng trên Coursera (<https://goo.gl/WBwU3K>).
2. Khoá học mới *Deep Learning Specialization* cũng của Andrew Ng (<https://goo.gl/ssXfYN>).
3. Các khoá CS224n: *Natural Language Processing with Deep Learning* (<https://goo.gl/6XTNkH>); CS231n: *Convolutional Neural Networks for Visual Recognition* (<http://cs231n.stanford.edu/>); CS246: *Mining Massive Data Sets* (<https://goo.gl/TEMQ9H>) của Stanford.
4. *Introduction to Computer Science and Programming Using Python* (<https://goo.gl/4nNXvJ>) của MIT.

### 0.8.2 Sách

1. C. Bishop, *Pattern Recognition and Machine Learning* (<https://goo.gl/pjgqRr>), Springer, 2006 [Bis06].
2. I. Goodfellow *et al.*, *Deep Learning* (<https://goo.gl/sXaGwV>), MIT press, 2016 [GBC16].
3. J. Friedman *et al.*, *The Elements of Statistical Learning* (<https://goo.gl/Qh9EkB>), Springer, 2001 [FHT01].
4. Y. Abu-Mostafa *et al.*, *Learning from data* (<https://goo.gl/SRfNFJ>), AMLBook New York, 2012 [AMMIL12].
5. S. JD Prince, *Computer Vision: Models, Learning, and Inference* (<https://goo.gl/9Fchf3>), Cambridge University Press, 2012 [Pri12].
6. S. Boyd *et al.*, *Convex Optimization* (<https://goo.gl/NomDpC>), Cambridge university press, 2004 [BV04].

Ngoài ra, các website *Machine Learning Mastery* (<https://goo.gl/5DwGbU>), *Pyimagesearch* (<https://goo.gl/5DwGbU>). Kaggle (<https://www.kaggle.com/>), Scikit-learn (<http://scikit-learn.org/>) cũng là các nguồn thông tin rất hữu ích.

## 0.9 Đóng góp ý kiến {#dong-gop-y-kien}

Mọi ý kiến đóng góp, phản hồi, báo lỗi cho nội dung của cuốn sách được tốt hơn đều đáng quý. Các bạn có thể gửi ý kiến tới `vuhuutiep@gmail.com` hoặc tạo một *issue* mới tại <https://goo.gl/zPYWKV>.

Cuốn sách sẽ tiếp tục được chỉnh sửa và thêm các chương mới *cho tới khi bản sách giấy được ra mắt*. Tất cả các bạn đã đặt ebook sẽ nhận được các bản cập nhật và một bản sách giấy (dự tính vào giữa năm 2018).

## 0.10 Vấn đề bản quyền {#ban-quyen}

Toàn bộ nội dung trên blog cũng như cuốn sách này (bao gồm cả source code và hình ảnh minh hoạ) đều thuộc bản quyền của tôi–Vũ Hữu Tiệp.

Tôi rất mong muốn kiến thức của mình tạo ra đến được với nhiều bạn đọc. Tuy nhiên, tôi không ủng hộ bất kỳ một hình thức sao chép không trích nguồn nào. Mọi trích dẫn cần được nêu rõ tên cuốn sách, tên tác giả (Vũ Hữu Tiệp), và link gốc tới blog. Các bài viết trích dẫn quá 25% toàn văn bất kỳ một post nào trên blog hoặc một chương trong cuốn sách này đều không được phép, trừ trường hợp có sự đồng ý của tác giả.

Mọi vấn đề liên quan đến sao chép, phân phát, đăng tải, sử dụng sách và blog, cũng như trao đổi, cộng tác, xin vui lòng liên hệ với tôi tại địa chỉ email vuhuutiep@gmail.com.

## 0.11 Lời cảm ơn {#loi-cam-on}

Trước hết, tôi xin cảm ơn bạn bè trong friend list Facebook của tôi đã nhiệt tình ủng hộ và chia sẻ blog ngay ngày đầu blog được ra mắt. Tôi cũng xin chân thành cảm ơn bạn đọc blog Machine Learning cơ bản và Facebook page Machine Learning cơ bản đã đồng hành cùng tôi trong suốt một năm qua. Không có độc giả, chắc chắn tôi không có đủ động lực viết hơn 30 bài trên blog và rất nhiều các ghi chép nhanh trên Facebook page.

Trong quá trình viết blog, tôi nhận được rất rất nhiều sự ủng hộ của bạn đọc về cả vật chất lẫn tinh thần. Không có những sự ủng hộ đó và những lời động viên viết sách, dự án này sẽ không thể được bắt đầu. Khi tôi đã bắt đầu, số lượng pre-order cuốn sách này tăng lên từng ngày. Tôi thực sự biết ơn các bạn đã pre-order cũng những lời nhắn gửi ấm áp. Quan trọng hơn hết, số lượng sách được đặt trước khi tôi hoàn thành khiến tôi tin rằng sản phẩm mình tạo ra đã mang lại những giá trị nhất định cho cộng đồng. Những điều đó góp phần tôi duy trì tinh thần làm việc và cố gắng hết mình để tạo ra một sản phẩm chất lượng.

Tôi may mắn nhận được những phản hồi tích cực cũng như các góp ý từ các thầy cô trong các trường đại học lớn trong và ngoài nước. Tôi xin được gửi lời cảm ơn tới thầy Phạm Ngọc Nam và cô Nguyễn Việt Hương (ĐH Bách Khoa Hà Nội), thầy Chế Viết Nhật Anh (ĐH Bách Khoa Tp.HCM), thầy Nguyễn Thanh Tùng (ĐH Thủy Lợi), thầy Trần Duy Trác (ĐH Johns Hopkins), và anh Nguyễn Hồng Lâm (người hướng dẫn trong thời gian tôi thực tập tại U.S. Army Research Lab).

Tôi đặc biệt cảm ơn bạn Nguyễn Hoàng Linh và Hoàng Đức Huy, Đại học Waterloo–Canada, những người bạn đã nhiệt tình giúp tôi xây dựng trang FundaML.com giúp bạn đọc có thể học Python/Numpy trực tiếp trên trình duyệt. Tôi cũng xin cảm ơn bạn Lê Việt Hải–nghiên cứu sinh ngành toán ứng dụng tại Penn State, và Đinh Hoàng Phong–kỹ sư phần mềm tại Facebook–đã góp ý sửa đổi rất nhiều điểm về ngôn ngữ và toán trong các bản nháp. Tôi tin rằng cuốn sách đã được sửa đổi rất nhiều so với phiên bản trên blog.

Tôi xin cảm ơn ba người bạn thân–Nguyễn Tiến Cường, Nguyễn Văn Giang, Vũ Đình Quyền–đã luôn động viên tôi và đóng góp nhiều phản hồi quý giá cho cuốn sách. Ngoài ra, tôi xin cảm ơn những người bạn thân thiết khác của tôi tại Penn State đã luôn bên cạnh tôi trong thời gian tôi thực hiện dự án, bao gồm gia đình anh Triệu Thanh Quang, gia đình anh Trần Quốc Long, bạn thân (cũng là một blogger) Nguyễn Phương Chi, và các đồng nghiệp John McKay, Tiantong Guo, Hojjat Mousavi, Omar Aldayel, và Mohammad Tofighi trong Phòng nghiên cứu Xử lý Thông tin và Thuật toán (Information Processing and Algorithm Laboratory–iPAL), ĐH bang Pennsylvania.

Cuối cùng và quan trọng nhất, tôi xin cảm ơn gia đình tôi, những người luôn ủng hộ tôi vô điều kiện và hỗ trợ tôi hết mình trong quá trình tôi thực hiện dự án này.

## 0.12 Bảng các ký hiệu {#bang-ky-hieu}

Các ký hiệu sử dụng trong sách được liệt kê trong [Bảng 0.1](#bang-0-1)

<div id="bang-0-1">

**Bảng 0.1**: Bảng các ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| $x, y, N, k$ | in nghiêng, thường hoặc hoa, là các số vô hướng |
| $\mathbf{x}, \mathbf{y}$ | in đậm, chữ thường, là các vector |
| $\mathbf{X}, \mathbf{Y}$ | in đậm, chữ hoa, là các ma trận |
| $\mathbb{R}$ | tập hợp các số thực |
| $\mathbb{N}$ | tập hợp các số tự nhiên |
| $\mathbb{C}$ | tập hợp các số phức |
| $\mathbb{R}^m$ | tập hợp các vector thực có $m$ phần tử |
| $\mathbb{R}^{m \times n}$ | tập hợp các ma trận thực có $m$ hàng, $n$ cột |
| $\mathbb{S}^n$ | tập hợp các ma trận vuông đối xứng bậc $n$ |
| $\mathbb{S}^n_+$ | tập hợp các ma trận nửa xác định dương bậc $n$ |
| $\mathbb{S}^n_{++}$ | tập hợp các ma trận xác định dương bậc $n$ |
| $\in$ | phần tử thuộc tập hợp |
| $\exists$ | tồn tại |
| $\forall$ | mọi |
| $\triangleq$ | ký hiệu là/bởi. Ví dụ $a \triangleq f(x)$ nghĩa là "ký hiệu $f(x)$ bởi $a$". |
| $x_i$ | phần tử thứ $i$ (tính từ 1) của vector $\mathbf{x}$ |
| $\text{sgn}(x)$ | hàm xác định dấu. Bằng 1 nếu $x \geq 0$, bằng -1 nếu $x < 0$. |
| $\exp(x)$ | $e^x$ |
| $\log(x)$ | logarit tự nhiên của số thực dương $x$ |
| $a_{ij}$ | phần tử hàng thứ $i$, cột thứ $j$ của ma trận $\mathbf{A}$ |
| $\mathbf{A}^T$ | chuyển vị của ma trận $\mathbf{A}$ |
| $\mathbf{A}^H$ | chuyển vị liên hợp (Hermitian) của ma trận phức $\mathbf{A}$ |
| $\mathbf{A}^{-1}$ | nghịch đảo của ma trận vuông $\mathbf{A}$, nếu tồn tại |
| $\mathbf{A}^{\dagger}$ | giả nghịch đảo của ma trận không nhất thiết vuông $\mathbf{A}$ |
| $\mathbf{A}^{-T}$ | chuyển vị của nghịch đảo của ma trận $\mathbf{A}$, nếu tồn tại |
| $\lVert\mathbf{x}\rVert_p$ | $\ell_p$ norm của vector $\mathbf{x}$ |
| $\lVert\mathbf{A}\rVert_F$ | Frobenius norm của ma trận $\mathbf{A}$ |
| $\text{diag}(\mathbf{A})$ | đường chéo chính của ma trận $\mathbf{A}$ |
| $\text{trace}(\mathbf{A})$ | trace của ma trận $\mathbf{A}$ |
| $\det(\mathbf{A})$ | định thức của ma trận vuông $\mathbf{A}$ |
| $\text{rank}(\mathbf{A})$ | hạng của ma trận $\mathbf{A}$ |
| o.w | *otherwise* – trong các trường hợp còn lại |
| $\frac{\partial f}{\partial x}$ | đạo hàm của hàm số $f$ theo $x \in \mathbb{R}$ |
| $\nabla_{\mathbf{x}}f$ | gradient (đạo hàm) của hàm số $f$ theo $\mathbf{x}$ ($\mathbf{x}$ là vector hoặc ma trận) |
| $\nabla_{\mathbf{x}}^2f$ | đạo hàm bậc hai của hàm số $f$ theo $\mathbf{x}$, còn được gọi là *Hessian* |
| $\odot$ | Hadamard product (elementwise product). Phép nhân từng phần tử của hai vector hoặc ma trận cùng kích thước. |
| $\propto$ | tỉ lệ với |
| v.v. | vân vân |

</div>
