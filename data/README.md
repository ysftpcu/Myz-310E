# Veri

Deney verisi notebook içinde üretilir; dışarıdan veri seti indirilmez. Bu klasör üretimin girdilerini içerir.

- `units.csv`: 62 birim (34 tek sembol, 28 türetilmiş) ve (M, L, T, I) boyut üsleri. Soruların doğru cevabı bu vektörlerden hesaplanır.
- `fewshot_prompt.txt`: Ana deneyde kullanılan few-shot prompt'un tam metni, örnek bir test sorusuyla.

Üretilen sorular ve modelin cevapları `results/ana_deney/behavior.csv` ve `results/kontrol_deneyi/control_behavior.csv` dosyalarındadır.
