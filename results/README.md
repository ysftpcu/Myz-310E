# Sonuç dosyaları

Her klasör bir notebook'un çıktısıdır. Figürlerin adları ve eksen etiketleri İngilizcedir. Bütün oranlar 0–1 arasındadır. Güven aralıkları %95 bootstrap aralığıdır.

## ana_deney/ (MYZ310E_boyut_temsili.ipynb, Qwen3-1.7B)

| Dosya | İçerik |
|---|---|
| `behavior.csv` | Her soru: birimler, kategori, doğru cevap, logit farkı (Yes − No), doğru/yanlış |
| `probe_by_layer.csv` | Katman başına probe doğruluğu: gerçek model, rastgele model, karıştırılmış etiketler |
| `patching_heatmap.csv` | Katman × pozisyon için normalize geri kazanım |
| `patching_components.csv` | Katman başına attention ve MLP çıktılarının geri kazanımı |
| `summary.json` | Bütün sayısal özet: davranış, regresyon katsayıları, probe ve patching |
| `F1`–`F6` | Doğruluk, logit farkı, regresyon, probe, patching ısı haritası, taşınma eğrileri, attention ve MLP |

## kontrol_deneyi/ (MYZ310E_kontrol.ipynb)

İki soru kalıbı (A, B) × iki seed. `control_behavior.csv` soru bazında, `control_summary.json` özet. C1 doğruluk, C2 regresyon.

## ek_analiz/ (scripts/onek_analizi.py)

F7: Aynı boyutlu çiftler; aynı sembol, SI öneki farkı (m + km) ve farklı birim adı (s + h) olarak ayrılmış.

## deney2/ (MYZ310E_deney2_dusunme.ipynb)

| Dosya | İçerik |
|---|---|
| `deney2_questions.csv` | 210 soru × dört koşul (K0 few-shot, K1 sohbet, K2 önce boyut yaz, K3 düşünme modu). `K3_think_tokens` düşünme uzunluğu, `*_forced` cevabın metinden okunamayıp logitten alındığını gösterir. |
| `deney2_texts.jsonl` | Modelin K2 ve K3'te ürettiği metinler |
| `deney2_dimension_answers.csv` | Boyutu (M, L, T, I) olarak doğrudan sorma deneyi |
| `D1`, `D2` | Koşullara göre doğruluk; bilgi ile kullanım karşılaştırması |

Deney 4 ve Deney 5 bu dosyadaki soruları kullanır.

## deney3/ (MYZ310E_deney3_boyut_alt_uzayi.ipynb)

`deney3_by_layer.csv`: katman başına her müdahalenin geri kazanımı (A boyut takası, D kimlik takası, E silme ve rastgele kontrolleri). `deney3_pairs.csv`: kullanılan temiz/bozuk çiftler. E1 takas, E2 silme.

## olcek/ (MYZ310E_ana_deney_0.6B / _4B.ipynb)

`results_0.6B/` ve `results_4B/` ana deneyle aynı yapıdadır. `olcek_ozet.csv` üç modeli tek tabloda karşılaştırır. S1 ve S2 `scripts/olcek_figurleri.py` ile yeniden üretilebilir.

## deney4/ (MYZ310E_deney4_probe_kontrolcusu.ipynb)

`deney4_questions.csv`: her soru için doğrudan cevap, düşünme modu, probe kontrolcüsü ve hibrit yöntemin doğru/yanlış sonucu. `scope = 1` iki birimin de tek sembollü olduğunu, `src = extra` dengeleme için eklenen farklı boyutlu soruları gösterir. P1 gruplara göre doğruluk, P2 doğruluk ve maliyet.

## deney4_olcek/ (MYZ310E_deney4_0.6B / _4B.ipynb)

Kontrolcünün 0.6B ve 4B'deki sonuçları. P3 üç modeli karşılaştırır.

## deney5/ (MYZ310E_deney5_bilesik_ve_alakasiz.ipynb)

Qwen3-1.7B, 8,6 dk (L4). 258 soru: Deney 2'nin 210 sorusu ve 48 alışılmadık eşitlik (28 Evet, 20 Hayır).

| Dosya | İçerik |
|---|---|
| `deney5_questions.csv` | Soru başına doğrudan cevap, düşünme modu, Çözüm A ve Çözüm B'nin doğru/yanlış sonucu. `set` = `deney2` / `absurd`, `A_cover` birimin bütün sembollerinin probe sınıflarında olup olmadığını, `K3_think_tokens` düşünme uzunluğunu gösterir. |
| `deney5_thinking_texts.jsonl` | Alışılmadık eşitliklerde modelin düşünme metinleri |
| `deney5_summary.json` | Probe ayarları, katman taraması, grup bazında doğruluk ve %95 güven aralıkları |
| `U1` | Gruplara göre dört yöntemin doğruluğu |
| `U2` | 48 alışılmadık eşitliğin her biri, yöntem yöntem |

- **Çözüm A** (birimi sembollere ayır, her sembolün boyut sınıfını 10. katmandan oku, üsleri topla): sembol probe'u hiç görmediği birimlerde %97 (43 birim, 12 sınıf, mol ve K dahil). Alışılmadık eşitliklerde %90, Deney 2 sorularında %84. Bütün hataları aynı boyutlu çiftlerde "Hayır" demesi: 80 farklı boyutlu çiftin hepsini doğru buldu, yanlış bir "Evet" hiç vermedi.
- **Çözüm B** (cevabı son token'dan okuyan ikili probe, 22. katman, çapraz doğrulama %93): alışılmadık eşitliklerde %40, aynı boyutlu olanlarda %14. Modelin kendi önyargılı kararını öğreniyor, boyutu değil.
- **Kademeli kullanım** (A "Evet" derse kabul et, "Hayır" derse düşünme moduna sor): Deney 2'de %97 ve soru başına 254 token, alışılmadık eşitliklerde %94 ve 300 token. Düşünme modu tek başına %95 / %85 ve ~540 token. Bu kural sonuçlara bakılarak tanımlandı, yeni sorularda doğrulanması gerekiyor.

## deney6/ ve deney6_smollm2/ (MYZ310E_deney6_kaliplar / _SmolLM2.ipynb)

Qwen3-1.7B (15 dk) ve SmolLM2-1.7B-Instruct (8 dk), L4.

| Dosya | İçerik |
|---|---|
| `deney6_templates.csv` | Deney 4'ün 270 sorusu × 6 kalıp. `direct` ve `checker` "aynı boyut" yargısıdır (ters kalıpta da 1 = aynı). `checker_own`: o kalıpla eğitilmiş probe. |
| `deney6_new_questions.csv` | 120 yeni bileşik eşitlik (60 Evet, 60 Hayır); Hayır soruları boyutu az farkla tutmayan ifadelerdir |
| `deney6_thinking_texts.jsonl` | Yeni sorularda düşünme metinleri (sadece Qwen3) |
| `R1`, `R2` | Kalıplara göre doğruluk; yeni bileşik birimler |

- **Kalıplar:** probe ve katman sadece orijinal kalıpla seçildi. Tek sembollü birimlerde dengeli doğruluk Qwen3'te doğrudan cevapta %61–78, kontrolcüde %94–96. SmolLM2'de %52–65 ve %89–96 (en düşüğü Türkçe kalıp).
- **Önyargı modele göre değişiyor:** Qwen3 "aynı boyutta değil"e, SmolLM2 "aynı boyutta"ya kayıyor. Ters kalıpta SmolLM2 yön değiştiriyor, yani soru ne olursa olsun "Yes" demeye yatkın. Qwen3 ters kalıpta da "aynı değil" diyor, yani eğilimi "No" kelimesine değil yargıya ait.
- **Tutarlılık:** aynı soruya altı kalıpta da aynı yargı (tek sembol): Qwen3 doğrudan %70, kontrolcü %99; SmolLM2 %21 ve %92.
- **Yeni bileşik eşitlikler:** A %92,5 (iki modelde de), yanlış "Evet" 0/60. Doğrudan cevap ~%50.
- **Kademeli kural doğrulanmadı:** Deney 5'te seçilen kural yeni sorularda %86, A'nın tek başına %92,5'inin altında (eşli fark anlamlı değil, p = 0,17). Hataların 17'sinden 16'sı düşünme metni 1024 token sınırında kesilen farklı boyutlu sorularda. Daha uzun sınırla sonucun ne olacağı denenmedi.
- **Sistematik hata:** her iki modelde de probe eV'yi voltaj okuyor. Kontrolcünün eV ile ilgili hatalarının, Qwen3'te bütün yanlış "Evet"lerin (eV ile mV) kaynağı bu. Buradaki probe 12 sınıflı ve 8. katmanda; Deney 4'teki (9 sınıf, 10. katman) aynı boyutlu tek sembollü sorularda %99, buradaki %91.
- **Gösterim notu:** Deney 5'in 48 sorusundan 5'inde payda parantezsizdi (`J·mol/mol·m`). Bunlar çıkarılınca A %90 yerine %88. Deney 6'da parantez kullanıldı.

## deney7/ (MYZ310E_deney7_saglamlik.ipynb, scripts/statik_vektor_karsilastirmasi.py)

Qwen3-1.7B ve SmolLM2-1.7B-Instruct, 54 dk (L4). Makale öncesi sağlamlık kontrolleri.

| Dosya | İçerik |
|---|---|
| `deney7_summary.json` | A (aile-dışarıda probe), B (5 seed), C (patching), D (uzun düşünme) sonuçları |
| `static_baselines.json` | Dil modeli olmadan: karakter n-gramları, GloVe, word2vec |
| `deney7_long_thinking.csv`, `deney7_thinking_texts.jsonl` | Deney 6'nın 120 sorusu, 4096 token sınırı |
| `V1`, `V2`, `V3` | A, C ve D figürleri |

- **A. Harf benzerliği değil:** m, km, cm, mm, nm birlikte çıkarılınca (30 aile, 7 sınıf) probe Qwen3'te girdi gömmesinde %37, 10. katmanda %94; SmolLM2'de %44 ve %96. Karşılaştırma: karakter n-gramları %6–20, sabit kelime vektörleri %73–77. 10. katmanın en iyi taban çizgisine (word2vec, açık ad) farkı Qwen3'te +17 puan [3, 31], SmolLM2'de +19 [7, 32].
- **Eski test kolaydı:** birim-dışarıda-bırak testinde sadece harflere bakan yöntem %76 yapıyor. O testteki %96 tek başına "model biliyor" kanıtı sayılmamalı; asıl kanıt A.
- **B. Seed:** kontrolcünün dengeli doğruluğu 5 seed'de Qwen3 %94,4 ± 1,8, SmolLM2 %95,5 ± 0,4 (doğrudan %74,8 ± 2,0 ve %62,3 ± 2,8). Deney 4'teki %99 tek seed'in üst ucunda bir değer.
- **C. Mekanizma iki modelde de var:** hiçbir çift elenmeden (192 çift) bilgi iki modelde de 15. katmanda (28 ve 24 katmanın) son pozisyona geçiyor; üç seed'de de aynı katman. SmolLM2'de etki küçük (logit farkı 0,29; Qwen3 4,81).
- **D. Uzun düşünme:** 4096 token sınırıyla düşünme modu %83'ten %95,8'e çıkıyor (118/120 soru bitti, ort. 1064 token). A %92,5 ile arasındaki fark anlamlı değil (p = 0,42). A'nın üstünlüğü doğruluk değil, metin üretmemesi.
- **Kademeli kural:** uzun sınırla %99,2 (A'ya karşı p = 0,02; düşünme moduna karşı p = 0,13), ort. 717 token. Sınır, kural 1024 tokende başarısız olduktan sonra ve aynı sorularda değiştirildi; bağımsız bir doğrulama değildir.
