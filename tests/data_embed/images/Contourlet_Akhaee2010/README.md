# Akhaee, Sahraeian, Marvasti (2010): экспериментальные изображения

Статья *Contourlet-Based Image Watermarking Using Optimum Detector in a Noisy Environment*, рис. 9, использует пять изображений 512×512: Baboon, Barbara, Map, Bridge и Couple.

Четыре изображения (кроме Map) скачаны как 8-битные BMP 512×512 из коллекции Ashi-LAB, опубликованной для воспроизведения исследований: https://asssy.sakura.ne.jp/idba.html . Сцены визуально совпадают с рис. 9. Статья не указывает файлы-оригиналы и их контрольные суммы, поэтому побитовое совпадение не доказано.

| Файл | Имя в статье | URL исходного файла | SHA-256 файла в репозитории |
| --- | --- | --- | --- |
| `baboon.bmp` | Baboon (Mandrill) | https://asssy.sakura.ne.jp/images/sidba/mandrill512.bmp | `ED65612901C7FEFC8D3A9DFDF4834061B8B332D37B985818F6BE81C50E0D632E` |
| `barbara.bmp` | Barbara | https://asssy.sakura.ne.jp/images/sidba/barbara512.bmp | `B88B3E38190107811FE606981B1B1DAA01963F1EBE04787ABD2484F28406C931` |
| `bridge.bmp` | Bridge (Stream and Bridge) | https://asssy.sakura.ne.jp/images/sidba/bridge512.bmp | `9E762CF7A2B2508936458307AB811FCE87A9A6DF036FBBEAD35E6D41F9F5CD0D` |
| `couple.bmp` | Couple | https://asssy.sakura.ne.jp/images/sidba/couple512.bmp | `1D1A28FFD8577BB16206E71EC9C8A147D18FD79DA6F33A631F612ABACA03BB6A` |
| `map.bmp` | Map | https://sipi.usc.edu/database/download.php?img=wash-ir&vol=aerials | `2A4C1E4426B8B81C2312E1F4EC9AE574022EC5175D40C20A440966A714D38CB7` |

`map.bmp` **реконструирован**, а не скачан как готовый 512×512 файл. Исходник USC-SIPI `wash-ir` — цветной инфракрасный снимок Вашингтона 2250×2250, SHA-256 `FDB78B9E3A4CF96661CE62521A549D0B4078C43127D22EE826FF07C26F542963`. Использован канал R, затем уменьшение до 512×512 с бикубической интерполяцией Pillow. Географическая сцена и разветвление реки совпадают с рис. 9; кадрирование и тоновая обработка в статье не указаны, и авторский вариант Map визуально отличается от этой реконструкции. Для строгого сопоставления численных результатов на Map потребуется авторский исходный файл.
