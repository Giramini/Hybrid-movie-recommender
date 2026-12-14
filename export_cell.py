# Dán vào cell cuối notebook, chạy sau khi đã train model_hybrid
import os

_, _, item_id_map, _ = dataset.mapping()
titles = sorted(item_id_map, key=item_id_map.get)
_, vectors = model_hybrid.get_item_representations(item_features.astype(np.float32))
genre_of = dict(zip(netflix_data['unique_movie_title'], netflix_data['genres']))
cold_set = set(cold_items)

os.makedirs('../app', exist_ok=True)
np.savez_compressed(
    '../app/model.npz',
    vectors=vectors.astype(np.float32),
    titles=np.array(titles, dtype=str),
    genres=np.array([genre_of[t] for t in titles], dtype=str),
    cold=np.array([t in cold_set for t in titles]),
)
print('Đã lưu app/model.npz')
