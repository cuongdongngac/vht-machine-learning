import { defineConfig } from 'vitepress';
// KaTeX offline: render công thức lúc build, font đóng gói kèm bundle.
import { mathKatex } from './math-katex.mts';
import footnote from 'markdown-it-footnote';

export default defineConfig({
  lang: 'vi-VN',
  title: 'Machine Learning Cơ Bản',
  description: 'Machine Learning Cơ Bản — Vũ Hữu Tiệp (bản web đọc offline, công thức KaTeX)',
  cleanUrls: true,
  lastUpdated: false,

  head: [
    ['meta', { name: 'viewport', content: 'width=device-width, initial-scale=1, viewport-fit=cover' }],
    ['link', { rel: 'manifest', href: '/manifest.webmanifest' }],
    ['meta', { name: 'theme-color', content: '#2563eb' }],
    ['meta', { name: 'mobile-web-app-capable', content: 'yes' }],
    ['meta', { name: 'apple-mobile-web-app-capable', content: 'yes' }],
    ['meta', { name: 'apple-mobile-web-app-status-bar-style', content: 'default' }],
    ['meta', { name: 'apple-mobile-web-app-title', content: 'ML Cơ Bản' }],
    ['link', { rel: 'apple-touch-icon', href: '/icons/apple-touch-icon.png' }],
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/icons/icon.svg' }],
    ['link', { rel: 'icon', type: 'image/png', sizes: '32x32', href: '/icons/icon-32.png' }],
    ['link', { rel: 'icon', type: 'image/png', sizes: '192x192', href: '/icons/icon-192.png' }],
  ],

  markdown: {
    // Không dùng markdown.math (MathJax) — dùng plugin KaTeX tự viết
    // (xem chú thích đầu file math-katex.mts để biết vì sao).
    config(md) {
      md.use(mathKatex);
      md.use(footnote);
    },
  },

  themeConfig: {
    siteTitle: 'Machine Learning Cơ Bản',

    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: 'Tìm kiếm',
            buttonAriaLabel: 'Tìm kiếm nội dung sách',
          },
          modal: {
            noResultsText: 'Không tìm thấy kết quả cho',
            resetButtonTitle: 'Xóa từ khóa',
            footer: {
              selectText: 'Chọn',
              navigateText: 'Di chuyển',
              closeText: 'Đóng',
            },
          },
        },
      },
    },

    // Bỏ cột mục lục phải: sidebar trái đã liệt kê mục của chương hiện tại.
    outline: false,

    docFooter: {
      prev: 'Mục trước',
      next: 'Mục tiếp theo',
    },

    sidebarMenuLabel: 'Mục lục chương',
    returnToTopLabel: 'Lên đầu trang',
    darkModeSwitchLabel: 'Giao diện',
    lightModeSwitchTitle: 'Chuyển sang giao diện sáng',
    darkModeSwitchTitle: 'Chuyển sang giao diện tối',

    // Sidebar khai báo theo từng chương: chỉ hiện mục của chương đang học.
    sidebar: {
      '/ch00/': [
        {
          text: 'Mở đầu · Lời tác giả',
          items: [
            { text: 'Lời tác giả', link: '/ch00/loi-tac-gia' },
            { text: 'Mục đích của cuốn sách', link: '/ch00/loi-tac-gia#muc-dich' },
            { text: 'Hướng tiếp cận', link: '/ch00/loi-tac-gia#huong-tiep-can' },
            { text: 'Đối tượng', link: '/ch00/loi-tac-gia#doi-tuong' },
            { text: 'Yêu cầu về kiến thức', link: '/ch00/loi-tac-gia#yeu-cau-kien-thuc' },
            { text: 'Source code đi kèm', link: '/ch00/loi-tac-gia#source-code' },
            { text: 'Bố cục của cuốn sách', link: '/ch00/loi-tac-gia#bo-cuc' },
            { text: 'Các lưu ý về ký hiệu', link: '/ch00/loi-tac-gia#ky-hieu' },
            { text: 'Tham khảo thêm', link: '/ch00/loi-tac-gia#tham-khao-them' },
            { text: 'Đóng góp ý kiến', link: '/ch00/loi-tac-gia#dong-gop-y-kien' },
            { text: 'Vấn đề bản quyền', link: '/ch00/loi-tac-gia#ban-quyen' },
            { text: 'Lời cảm ơn', link: '/ch00/loi-tac-gia#loi-cam-on' },
            { text: 'Bảng các ký hiệu', link: '/ch00/loi-tac-gia#bang-ky-hieu' },
          ],
        },
      ],
      '/ch01/': [
        {
          text: 'Chương 1 · Ôn tập Đại số tuyến tính',
          items: [
            { text: 'Ôn tập Đại số tuyến tính', link: '/ch01/on-tap-dai-so-tuyen-tinh' },
            { text: 'Lưu ý về ký hiệu', link: '/ch01/on-tap-dai-so-tuyen-tinh#luu-y-ky-hieu' },
            { text: 'Chuyển vị và Hermitian', link: '/ch01/on-tap-dai-so-tuyen-tinh#chuyen-vi-hermitian' },
            { text: 'Phép nhân hai ma trận', link: '/ch01/on-tap-dai-so-tuyen-tinh#nhan-hai-ma-tran' },
            { text: 'Ma trận đơn vị và nghịch đảo', link: '/ch01/on-tap-dai-so-tuyen-tinh#don-vi-nghich-dao' },
            { text: 'Một vài ma trận đặc biệt khác', link: '/ch01/on-tap-dai-so-tuyen-tinh#ma-tran-dac-biet' },
            { text: 'Định thức', link: '/ch01/on-tap-dai-so-tuyen-tinh#dinh-thuc' },
            { text: 'Tổ hợp tuyến tính, không gian sinh', link: '/ch01/on-tap-dai-so-tuyen-tinh#to-hop-tuyen-tinh' },
            { text: 'Hạng của ma trận', link: '/ch01/on-tap-dai-so-tuyen-tinh#hang-ma-tran' },
            { text: 'Hệ trực chuẩn, ma trận trực giao', link: '/ch01/on-tap-dai-so-tuyen-tinh#truc-chuan-truc-giao' },
            { text: 'Biểu diễn vector theo hệ cơ sở', link: '/ch01/on-tap-dai-so-tuyen-tinh#bieu-dien-he-co-so' },
            { text: 'Trị riêng và vector riêng', link: '/ch01/on-tap-dai-so-tuyen-tinh#tri-rieng-vector-rieng' },
            { text: 'Chéo hoá ma trận', link: '/ch01/on-tap-dai-so-tuyen-tinh#cheo-hoa-ma-tran' },
            { text: 'Ma trận xác định dương', link: '/ch01/on-tap-dai-so-tuyen-tinh#ma-tran-xac-dinh-duong' },
            { text: 'Chuẩn của vector và ma trận', link: '/ch01/on-tap-dai-so-tuyen-tinh#chuan-vector-ma-tran' },
          ],
        },
      ],
      '/ch02/': [
        {
          text: 'Chương 2 · Giải tích ma trận',
          items: [
            { text: 'Giải tích ma trận', link: '/ch02/giai-tich-ma-tran' },
            { text: 'Đạo hàm hàm vô hướng', link: '/ch02/giai-tich-ma-tran#dao-ham-vo-huong' },
            { text: 'Đạo hàm hàm vector', link: '/ch02/giai-tich-ma-tran#dao-ham-vector' },
            { text: 'Tính chất đạo hàm', link: '/ch02/giai-tich-ma-tran#tinh-chat-dao-ham' },
            { text: 'Đạo hàm các hàm thường gặp', link: '/ch02/giai-tich-ma-tran#ham-so-thuong-gap' },
            { text: 'Bảng các đạo hàm', link: '/ch02/giai-tich-ma-tran#bang-dao-ham' },
            { text: 'Kiểm tra đạo hàm', link: '/ch02/giai-tich-ma-tran#kiem-tra-dao-ham' },
          ],
        },
      ],
      '/ch03/': [
        {
          text: 'Chương 3 · Ôn tập Xác suất',
          items: [
            { text: 'Ôn tập Xác suất', link: '/ch03/on-tap-xac-suat' },
            { text: 'Xác Suất', link: '/ch03/on-tap-xac-suat#xac-suat' },
            { text: 'Một vài phân phối thường gặp', link: '/ch03/on-tap-xac-suat#phan-phoi-thuong-gap' },
          ],
        },
      ],
      '/ch04/': [
        {
          text: 'Chương 4 · Maximum Likelihood và MAP',
          items: [
            { text: 'Maximum Likelihood và MAP', link: '/ch04/maximum-likelihood-map' },
            { text: 'Giới thiệu', link: '/ch04/maximum-likelihood-map#gioi-thieu' },
            { text: 'Maximum likelihood estimation', link: '/ch04/maximum-likelihood-map#maximum-likelihood-estimation' },
            { text: 'Maximum a Posteriori', link: '/ch04/maximum-likelihood-map#maximum-a-posteriori' },
            { text: 'Tóm tắt', link: '/ch04/maximum-likelihood-map#tom-tat' },
          ],
        },
      ],
      '/ch05/': [
        {
          text: 'Chương 5 · Các khái niệm cơ bản',
          items: [
            { text: 'Các khái niệm cơ bản', link: '/ch05/cac-khai-niem-co-ban' },
            { text: 'Nhiệm vụ, T', link: '/ch05/cac-khai-niem-co-ban#nhiem-vu' },
            { text: 'Phép đánh giá, P', link: '/ch05/cac-khai-niem-co-ban#phep-danh-gia' },
            { text: 'Kinh nghiệm, E', link: '/ch05/cac-khai-niem-co-ban#kinh-nghiem' },
            { text: 'Hàm mất mát và tham số mô hình', link: '/ch05/cac-khai-niem-co-ban#ham-mat-mat' },
          ],
        },
      ],
      '/ch06/': [
        {
          text: 'Chương 6 · Giới thiệu về feature engineering',
          items: [
            { text: 'Giới thiệu về feature engineering', link: '/ch06/gioi-thieu-feature-engineering' },
            { text: 'Giới thiệu', link: '/ch06/gioi-thieu-feature-engineering#gioi-thieu' },
            { text: 'Mô hình chung', link: '/ch06/gioi-thieu-feature-engineering#mo-hinh-chung' },
            { text: 'Ví dụ về Feature Engineering', link: '/ch06/gioi-thieu-feature-engineering#vi-du-feature-engineering' },
            { text: 'Transfer Learning', link: '/ch06/gioi-thieu-feature-engineering#transfer-learning' },
            { text: 'Chuẩn hoá vector đặc trưng', link: '/ch06/gioi-thieu-feature-engineering#chuan-hoa' },
            { text: 'Đọc thêm', link: '/ch06/gioi-thieu-feature-engineering#doc-them' },
          ],
        },
      ],
      '/ch08/': [
        {
          text: 'Chương 8 · Overfitting',
          items: [
            { text: 'Overfitting', link: '/ch08/overfitting' },
            { text: 'Giới thiệu', link: '/ch08/overfitting#gioi-thieu' },
            { text: 'Validation', link: '/ch08/overfitting#validation' },
            { text: 'Regularization', link: '/ch08/overfitting#regularization' },
            { text: 'Đọc thêm', link: '/ch08/overfitting#doc-them' },
          ],
        },
      ],
      '/ch09/': [
        {
          text: 'Chương 9 · K-nearest neighbors',
          items: [
            { text: 'K-nearest neighbors', link: '/ch09/k-nearest-neighbors' },
            { text: 'Giới thiệu', link: '/ch09/k-nearest-neighbors#gioi-thieu' },
            { text: 'Tính khoảng cách hiệu quả', link: '/ch09/k-nearest-neighbors#tinh-khoang-cach-hieu-qua' },
            { text: 'Ví dụ trên cơ sở dữ liệu Iris', link: '/ch09/k-nearest-neighbors#vi-du-iris' },
            { text: 'Thảo luận', link: '/ch09/k-nearest-neighbors#thao-luan' },
          ],
        },
      ],
      '/ch10/': [
        {
          text: 'Chương 10 · K-means clustering',
          items: [
            { text: 'K-means clustering', link: '/ch10/k-means-clustering' },
            { text: 'Giới thiệu', link: '/ch10/k-means-clustering#gioi-thieu' },
            { text: 'Phân tích toán học', link: '/ch10/k-means-clustering#phan-tich-toan-hoc' },
            { text: 'Ví dụ trên Python', link: '/ch10/k-means-clustering#vi-du-python' },
            { text: 'Phân nhóm chữ số viết tay', link: '/ch10/k-means-clustering#phan-nhom-chu-so' },
            { text: 'Tách vật thể trong ảnh', link: '/ch10/k-means-clustering#tach-vat-the' },
            { text: 'Image Compression', link: '/ch10/k-means-clustering#image-compression' },
            { text: 'Thảo luận', link: '/ch10/k-means-clustering#thao-luan' },
          ],
        },
      ],
      '/ch11/': [
        {
          text: 'Chương 11 · Naive Bayes classifier',
          items: [
            { text: 'Naive Bayes classifier', link: '/ch11/naive-bayes-classifier' },
            { text: 'Naive Bayes classifier', link: '/ch11/naive-bayes-classifier#naive-bayes' },
            { text: 'Các phân phối thường dùng trong NBC', link: '/ch11/naive-bayes-classifier#cac-phan-phoi' },
            { text: 'Ví dụ', link: '/ch11/naive-bayes-classifier#vi-du' },
            { text: 'Thảo luận', link: '/ch11/naive-bayes-classifier#thao-luan' },
          ],
        },
      ],
      '/ch12/': [
        {
          text: 'Chương 12 · Gradient descent',
          items: [
            { text: 'Gradient descent', link: '/ch12/gradient-descent' },
            { text: 'Giới thiệu', link: '/ch12/gradient-descent#gioi-thieu' },
            { text: 'GD cho hàm một biến', link: '/ch12/gradient-descent#gd-mot-bien' },
            { text: 'GD cho hàm nhiều biến', link: '/ch12/gradient-descent#gd-nhieu-bien' },
            { text: 'GD với momentum', link: '/ch12/gradient-descent#gd-momentum' },
            { text: 'Nesterov accelerated gradient', link: '/ch12/gradient-descent#nesterov' },
            { text: 'Stochastic gradient descent', link: '/ch12/gradient-descent#stochastic-gd' },
            { text: 'Thảo luận', link: '/ch12/gradient-descent#thao-luan' },
          ],
        },
      ],
      '/ch13/': [
        {
          text: 'Chương 13 · Perceptron',
          items: [
            { text: 'Perceptron learning algorithm', link: '/ch13/perceptron' },
            { text: 'Giới thiệu', link: '/ch13/perceptron#gioi-thieu' },
            { text: 'Thuật toán perceptron', link: '/ch13/perceptron#thuat-toan-perceptron' },
            { text: 'Ví dụ trên Python', link: '/ch13/perceptron#vi-du-python' },
            { text: 'Neural network đầu tiên', link: '/ch13/perceptron#neural-network-dau-tien' },
            { text: 'Thảo luận', link: '/ch13/perceptron#thao-luan' },
          ],
        },
      ],
      '/ch14/': [
        {
          text: 'Chương 14 · Logistic regression',
          items: [
            { text: 'Logistic regression', link: '/ch14/logistic-regression' },
            { text: 'Giới thiệu', link: '/ch14/logistic-regression#gioi-thieu' },
            { text: 'Hàm mất mát và tối ưu', link: '/ch14/logistic-regression#ham-mat-mat' },
            { text: 'Triển khai trên Python', link: '/ch14/logistic-regression#trien-khai-python' },
            { text: 'Tính chất', link: '/ch14/logistic-regression#tinh-chat' },
            { text: 'Chữ số viết tay', link: '/ch14/logistic-regression#phan-biet-chu-so' },
            { text: 'Phân lớp đa lớp', link: '/ch14/logistic-regression#bo-phan-lop-nhi-phan' },
            { text: 'Thảo luận', link: '/ch14/logistic-regression#thao-luan' },
          ],
        },
      ],
      '/ch15/': [
        {
          text: 'Chương 15 · Softmax regression',
          items: [
            { text: 'Softmax regression', link: '/ch15/softmax-regression' },
            { text: 'Giới thiệu', link: '/ch15/softmax-regression#gioi-thieu' },
            { text: 'Softmax function', link: '/ch15/softmax-regression#softmax-function' },
            { text: 'Hàm mất mát và tối ưu', link: '/ch15/softmax-regression#ham-mat-mat' },
            { text: 'Ví dụ trên Python', link: '/ch15/softmax-regression#vi-du-python' },
            { text: 'Thảo luận', link: '/ch15/softmax-regression#thao-luan' },
          ],
        },
      ],
      '/ch16/': [
        {
          text: 'Chương 16 · MLP và backpropagation',
          items: [
            { text: 'MLP và backpropagation', link: '/ch16/multilayer-neural-network-backpropagation' },
            { text: 'Giới thiệu', link: '/ch16/multilayer-neural-network-backpropagation#gioi-thieu' },
            { text: 'Ký hiệu và khái niệm', link: '/ch16/multilayer-neural-network-backpropagation#ky-hieu-va-khai-niem' },
            { text: 'Hàm kích hoạt', link: '/ch16/multilayer-neural-network-backpropagation#ham-kich-hoat' },
            { text: 'Backpropagation', link: '/ch16/multilayer-neural-network-backpropagation#backpropagation' },
            { text: 'Ví dụ trên Python', link: '/ch16/multilayer-neural-network-backpropagation#vi-du-python' },
            { text: 'Tránh overfitting', link: '/ch16/multilayer-neural-network-backpropagation#tranh-overfitting' },
            { text: 'Đọc thêm', link: '/ch16/multilayer-neural-network-backpropagation#doc-them' },
          ],
        },
      ],
      '/ch17/': [
        {
          text: 'Chương 17 · Content-based recommendation',
          items: [
            { text: 'Content-based recommendation', link: '/ch17/content-based-recommendation' },
            { text: 'Giới thiệu', link: '/ch17/content-based-recommendation#gioi-thieu' },
            { text: 'Utility matrix', link: '/ch17/content-based-recommendation#utility-matrix' },
            { text: 'Content-based', link: '/ch17/content-based-recommendation#content-based' },
            { text: 'Bài toán MovieLens 100k', link: '/ch17/content-based-recommendation#movielens' },
            { text: 'Thảo luận', link: '/ch17/content-based-recommendation#thao-luan' },
          ],
        },
      ],
      '/ch18/': [
        {
          text: 'Chương 18 · Neighborhood-based CF',
          items: [
            { text: 'Neighborhood-based CF', link: '/ch18/neighborhood-based-collaborative-filtering' },
            { text: 'Giới thiệu', link: '/ch18/neighborhood-based-collaborative-filtering#gioi-thieu' },
            { text: 'User-user CF', link: '/ch18/neighborhood-based-collaborative-filtering#user-user-cf' },
            { text: 'Item-item CF', link: '/ch18/neighborhood-based-collaborative-filtering#item-item-cf' },
            { text: 'Lập trình Python', link: '/ch18/neighborhood-based-collaborative-filtering#lap-trinh-python' },
            { text: 'Thảo luận', link: '/ch18/neighborhood-based-collaborative-filtering#thao-luan' },
          ],
        },
      ],
      '/ch19/': [
        {
          text: 'Chương 19 · Matrix factorization CF',
          items: [
            { text: 'Matrix factorization CF', link: '/ch19/matrix-factorization-collaborative-filtering' },
            { text: 'Giới thiệu', link: '/ch19/matrix-factorization-collaborative-filtering#gioi-thieu' },
            { text: 'Matrix factorization CF', link: '/ch19/matrix-factorization-collaborative-filtering#matrix-factorization-cf' },
            { text: 'Lập trình Python', link: '/ch19/matrix-factorization-collaborative-filtering#lap-trinh-python' },
            { text: 'Thảo luận', link: '/ch19/matrix-factorization-collaborative-filtering#thao-luan' },
          ],
        },
      ],
      '/ch20/': [
        {
          text: 'Chương 20 · SVD',
          items: [
            { text: 'Singular value decomposition', link: '/ch20/singular-value-decomposition' },
            { text: 'Giới thiệu', link: '/ch20/singular-value-decomposition#gioi-thieu' },
            { text: 'Singular value decomposition', link: '/ch20/singular-value-decomposition#singular-value-decomposition' },
            { text: 'SVD cho image compression', link: '/ch20/singular-value-decomposition#svd-image-compression' },
            { text: 'Thảo luận', link: '/ch20/singular-value-decomposition#thao-luan' },
          ],
        },
      ],
      '/ch21/': [
        {
          text: 'Chương 21 · PCA',
          items: [
            { text: 'Principal component analysis', link: '/ch21/principal-component-analysis' },
            { text: 'PCA', link: '/ch21/principal-component-analysis#principal-component-analysis' },
            { text: 'Các bước PCA', link: '/ch21/principal-component-analysis#cac-buoc-pca' },
            { text: 'PCA và SVD', link: '/ch21/principal-component-analysis#pca-va-svd' },
            { text: 'Chọn số chiều', link: '/ch21/principal-component-analysis#chon-so-chieu' },
            { text: 'Lưu ý thực tế', link: '/ch21/principal-component-analysis#luu-y-thuc-te' },
            { text: 'Ứng dụng PCA', link: '/ch21/principal-component-analysis#ung-dung-pca' },
            { text: 'Thảo luận', link: '/ch21/principal-component-analysis#thao-luan' },
          ],
        },
      ],
      '/ch22/': [
        {
          text: 'Chương 22 · LDA',
          items: [
            { text: 'Linear discriminant analysis', link: '/ch22/linear-discriminant-analysis' },
            { text: 'Giới thiệu', link: '/ch22/linear-discriminant-analysis#gioi-thieu' },
            { text: 'LDA nhị phân', link: '/ch22/linear-discriminant-analysis#lda-nhi-phan' },
            { text: 'LDA nhiều lớp', link: '/ch22/linear-discriminant-analysis#lda-nhieu-lop' },
            { text: 'Ví dụ Python', link: '/ch22/linear-discriminant-analysis#vi-du-python' },
            { text: 'Thảo luận', link: '/ch22/linear-discriminant-analysis#thao-luan' },
          ],
        },
      ],
      '/ch23/': [
        {
          text: 'Chương 23 · Tập lồi và hàm lồi',
          items: [
            { text: 'Tập lồi và hàm lồi', link: '/ch23/tap-loi-va-ham-loi' },
            { text: 'Giới thiệu', link: '/ch23/tap-loi-va-ham-loi#gioi-thieu' },
            { text: 'Tập lồi – Convex sets', link: '/ch23/tap-loi-va-ham-loi#tap-loi' },
            { text: 'Convex functions', link: '/ch23/tap-loi-va-ham-loi#convex-functions' },
            { text: 'Tóm tắt', link: '/ch23/tap-loi-va-ham-loi#tom-tat' },
          ],
        },
      ],
      '/ch24/': [
        {
          text: 'Chương 24 · Bài toán tối ưu lồi',
          items: [
            { text: 'Bài toán tối ưu lồi', link: '/ch24/bai-toan-toi-uu-loi' },
            { text: 'Giới thiệu', link: '/ch24/bai-toan-toi-uu-loi#gioi-thieu' },
            { text: 'Nhắc lại bài toán tối ưu', link: '/ch24/bai-toan-toi-uu-loi#nhac-lai-bai-toan-toi-uu' },
            { text: 'Bài toán tối ưu lồi', link: '/ch24/bai-toan-toi-uu-loi#bai-toan-toi-uu-loi' },
            { text: 'Linear programming', link: '/ch24/bai-toan-toi-uu-loi#linear-programming' },
            { text: 'Quadratic programming', link: '/ch24/bai-toan-toi-uu-loi#quadratic-programming' },
            { text: 'Geometric Programming', link: '/ch24/bai-toan-toi-uu-loi#geometric-programming' },
            { text: 'Tóm tắt', link: '/ch24/bai-toan-toi-uu-loi#tom-tat' },
          ],
        },
      ],
      '/ch25/': [
        {
          text: 'Chương 25 · Duality',
          items: [
            { text: 'Duality', link: '/ch25/duality' },
            { text: 'Giới thiệu', link: '/ch25/duality#gioi-thieu' },
            { text: 'Hàm đối ngẫu Lagrange', link: '/ch25/duality#ham-doi-ngau-lagrange' },
            { text: 'Bài toán đối ngẫu Lagrange', link: '/ch25/duality#bai-toan-doi-ngau-lagrange' },
            { text: 'Các điều kiện tối ưu', link: '/ch25/duality#cac-dieu-kien-toi-uu' },
            { text: 'Tóm tắt', link: '/ch25/duality#tom-tat' },
          ],
        },
      ],
      '/ch26/': [
        {
          text: 'Chương 26 · Support vector machine',
          items: [
            { text: 'Support vector machine', link: '/ch26/support-vector-machine' },
            { text: 'Giới thiệu', link: '/ch26/support-vector-machine#gioi-thieu' },
            { text: 'Xây dựng bài toán tối ưu', link: '/ch26/support-vector-machine#xay-dung-bai-toan-toi-uu' },
            { text: 'Bài toán đối ngẫu của SVM', link: '/ch26/support-vector-machine#bai-toan-doi-ngau' },
            { text: 'Lập trình tìm nghiệm', link: '/ch26/support-vector-machine#lap-trinh-tim-nghiem' },
            { text: 'Tóm tắt và thảo luận', link: '/ch26/support-vector-machine#tom-tat-va-thao-luan' },
          ],
        },
      ],
      '/ch27/': [
        {
          text: 'Chương 27 · Soft-margin SVM',
          items: [
            { text: 'Soft-margin SVM', link: '/ch27/soft-margin-svm' },
            { text: 'Giới thiệu', link: '/ch27/soft-margin-svm#gioi-thieu' },
            { text: 'Phân tích toán học', link: '/ch27/soft-margin-svm#phan-tich-toan-hoc' },
            { text: 'Bài toán đối ngẫu Lagrange', link: '/ch27/soft-margin-svm#bai-toan-doi-ngau-lagrange' },
            { text: 'Bài toán tối ưu không ràng buộc', link: '/ch27/soft-margin-svm#bai-toan-toi-uu-khong-rang-buoc' },
            { text: 'Lập trình với soft-margin SVM', link: '/ch27/soft-margin-svm#lap-trinh-voi-soft-margin-svm' },
            { text: 'Tóm tắt và thảo luận', link: '/ch27/soft-margin-svm#tom-tat-va-thao-luan' },
          ],
        },
      ],
      '/ch28/': [
        {
          text: 'Chương 28 · Kernel SVM',
          items: [
            { text: 'Kernel SVM', link: '/ch28/kernel-svm' },
            { text: 'Giới thiệu', link: '/ch28/kernel-svm#gioi-thieu' },
            { text: 'Cơ sở toán học', link: '/ch28/kernel-svm#co-so-toan-hoc' },
            { text: 'Hàm số kernel', link: '/ch28/kernel-svm#ham-so-kernel' },
            { text: 'Ví dụ minh họa', link: '/ch28/kernel-svm#vi-du-minh-hoa' },
            { text: 'Tóm tắt', link: '/ch28/kernel-svm#tom-tat' },
          ],
        },
      ],
      '/ch29/': [
        {
          text: 'Chương 29 · Multi-class SVM',
          items: [
            { text: 'Multi-class SVM', link: '/ch29/multi-class-svm' },
            { text: 'Giới thiệu', link: '/ch29/multi-class-svm#gioi-thieu' },
            { text: 'Xây dựng hàm mất mát', link: '/ch29/multi-class-svm#xay-dung-ham-mat-mat' },
            { text: 'Tính hàm mất mát và đạo hàm', link: '/ch29/multi-class-svm#tinh-toan-ham-mat-mat-va-dao-ham' },
            { text: 'Thảo luận', link: '/ch29/multi-class-svm#thao-luan' },
          ],
        },
      ],
      '/ch30/': [
        {
          text: 'Chương 30 · Phương pháp nhân tử Lagrange',
          items: [
            { text: 'Phương pháp nhân tử Lagrange', link: '/ch30/phuong-phap-nhan-tu-lagrange' },
            { text: 'Phương pháp nhân tử Lagrange', link: '/ch30/phuong-phap-nhan-tu-lagrange#phuong-phap-nhan-tu-lagrange' },
            { text: 'Ví dụ 1', link: '/ch30/phuong-phap-nhan-tu-lagrange#vi-du-1' },
            { text: 'Ví dụ 2: ℓ₂ norm của ma trận', link: '/ch30/phuong-phap-nhan-tu-lagrange#vi-du-2-l2-norm-cua-ma-tran' },
          ],
        },
        {
          text: 'Tài liệu tham khảo',
          items: [
            { text: 'Danh mục tài liệu tham khảo', link: '/ch30/tai-lieu-tham-khao' },
            { text: 'A – D', link: '/ch30/tai-lieu-tham-khao#a-d' },
            { text: 'E – K', link: '/ch30/tai-lieu-tham-khao#e-k' },
            { text: 'L – R', link: '/ch30/tai-lieu-tham-khao#l-r' },
            { text: 'S – Z', link: '/ch30/tai-lieu-tham-khao#s-z' },
          ],
        },
      ],
      '/ch07/': [
        {
          text: 'Chương 7 · Linear regression',
          items: [
            { text: 'Linear regression', link: '/ch07/linear-regression' },
            { text: 'Giới thiệu', link: '/ch07/linear-regression#gioi-thieu' },
            { text: 'Xây dựng và tối ưu hàm mất mát', link: '/ch07/linear-regression#ham-mat-mat' },
            { text: 'Ví dụ trên Python', link: '/ch07/linear-regression#vi-du-python' },
            { text: 'Thảo luận', link: '/ch07/linear-regression#thao-luan' },
          ],
        },
      ],
    },
  },
});
