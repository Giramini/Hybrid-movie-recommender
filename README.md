# Hybrid Movie Recommender

Hệ thống gợi ý phim lai dùng **LightFM** (WARP loss). Mô hình kết hợp tương tác người dùng với đặc trưng nội dung, để gợi ý được cả những phim chưa có lượt tương tác nào (item cold-start).

## Pipeline

1. **EDA:** thể loại, ngôn ngữ, popularity, rating, doanh thu
2. **Tiền xử lý:** ghép tên phim với năm phát hành, loại trùng, điền giá trị thiếu
3. **Đặc trưng phim:** thể loại, ngôn ngữ, nhóm popularity, nhóm điểm (IMDB weighted rating)
4. **Tương tác giả lập:** 1.000 người dùng, mỗi người thích một thể loại chính
5. **Huấn luyện:** LightFM hybrid và LightFM chỉ dùng collaborative filtering (CF)
6. **Gợi ý:** lấy trung bình vector các phim đã thích, xếp hạng phim cold-start theo cosine similarity

## Dữ liệu

Netflix Movies Detailed up to 2025 (Kaggle): 16.000 phim, không có lịch sử xem của người dùng.

## Kết quả

Đánh giá trên 1.000 lượt thử, mỗi lượt chọn ngẫu nhiên 2 phim yêu thích và gợi ý 10 phim cold-start.

| Mô hình | Precision@10 | HitRate@10 |
|---|---|---|
| LightFM CF | 0.606 | 0.995 |
| LightFM Hybrid | 0.995 | 1.000 |

**Cách đọc số liệu:**

- Một phim được tính là liên quan nếu trùng ít nhất một thể loại với các phim đã thích.
- Thể loại cũng là đặc trưng đầu vào của mô hình hybrid, nên điểm cao là điều dễ đoán.
- Với phim cold-start, mô hình CF không học được gì về phim đó, nên con số của CF gần với mức gợi ý ngẫu nhiên.
- Kết quả chưa phản ánh chất lượng gợi ý với người dùng thật.

## Cấu trúc

```
├── app/                  # demo Streamlit
├── notebooks/movie_recommendation.ipynb
├── requirements.txt
└── data/                 # tự tạo, không push lên GitHub
```

## Cách chạy

Yêu cầu Python 3.11.

```bash
git clone https://github.com/Giramini/Hybrid-movie-recommender.git
cd Hybrid-movie-recommender
pip install numpy==1.26.4 cython==3.0.12
pip install -r requirements.txt
```

Tải dataset từ Kaggle, đặt vào `data/`, sửa đường dẫn file trong notebook rồi chạy lần lượt các cell.

## Demo

Sau khi chạy notebook và xuất `app/model.npz`:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

## Nhóm thực hiện

Đồ án môn Python cho Khoa học Dữ liệu.

- Hoàng Võ Trí Bảo
- Trần Minh Trí
- Đinh Võ Công Danh
