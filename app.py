import os
import json
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

st.set_page_config(
    page_title="Peta Prediksi Kemiskinan Kabupaten 2026",
    layout="wide"
)

# Koordinat geografis 416 kabupaten Indonesia (prov, wil) -> (lat, lon)
COORDS = {
    ("ACEH", "Aceh Barat"): (4.45, 96.18),
    ("ACEH", "Aceh Barat Daya"): (3.83, 96.88),
    ("ACEH", "Aceh Besar"): (5.38, 95.52),
    ("ACEH", "Aceh Jaya"): (4.85, 95.65),
    ("ACEH", "Aceh Selatan"): (3.16, 97.42),
    ("ACEH", "Aceh Singkil"): (2.35, 97.92),
    ("ACEH", "Aceh Tamiang"): (4.25, 98.00),
    ("ACEH", "Aceh Tengah"): (4.53, 96.87),
    ("ACEH", "Aceh Tenggara"): (3.37, 97.70),
    ("ACEH", "Aceh Timur"): (4.63, 97.62),
    ("ACEH", "Aceh Utara"): (4.98, 97.15),
    ("ACEH", "Bener Meriah"): (4.76, 96.87),
    ("ACEH", "Bireuen"): (5.10, 96.60),
    ("ACEH", "Gayo Lues"): (3.98, 97.35),
    ("ACEH", "Nagan Raya"): (4.16, 96.32),
    ("ACEH", "Pidie"): (5.08, 95.95),
    ("ACEH", "Pidie Jaya"): (5.15, 96.22),
    ("ACEH", "Simeulue"): (2.61, 96.08),
    ("SUMATERA UTARA", "Asahan"): (2.82, 99.55),
    ("SUMATERA UTARA", "Batu Bara"): (3.20, 99.45),
    ("SUMATERA UTARA", "Dairi"): (2.85, 98.25),
    ("SUMATERA UTARA", "Deli Serdang"): (3.42, 98.70),
    ("SUMATERA UTARA", "Humbang Hasundutan"): (2.26, 98.55),
    ("SUMATERA UTARA", "Karo"): (3.10, 98.35),
    ("SUMATERA UTARA", "Labuhan Batu"): (2.15, 100.05),
    ("SUMATERA UTARA", "Labuhan Batu Selatan"): (1.85, 100.12),
    ("SUMATERA UTARA", "Labuhan Batu Utara"): (2.42, 99.78),
    ("SUMATERA UTARA", "Langkat"): (3.78, 98.25),
    ("SUMATERA UTARA", "Mandailing Natal"): (0.85, 99.42),
    ("SUMATERA UTARA", "Nias"): (1.05, 97.75),
    ("SUMATERA UTARA", "Nias Barat"): (1.06, 97.52),
    ("SUMATERA UTARA", "Nias Selatan"): (0.68, 97.78),
    ("SUMATERA UTARA", "Nias Utara"): (1.35, 97.45),
    ("SUMATERA UTARA", "Padang Lawas"): (1.15, 99.85),
    ("SUMATERA UTARA", "Padang Lawas Utara"): (1.52, 99.68),
    ("SUMATERA UTARA", "Pakpak Bharat"): (2.56, 98.28),
    ("SUMATERA UTARA", "Samosir"): (2.60, 98.72),
    ("SUMATERA UTARA", "Serdang Bedagai"): (3.36, 99.05),
    ("SUMATERA UTARA", "Simalungun"): (2.92, 99.02),
    ("SUMATERA UTARA", "Tapanuli Selatan"): (1.48, 99.25),
    ("SUMATERA UTARA", "Tapanuli Tengah"): (1.85, 98.78),
    ("SUMATERA UTARA", "Tapanuli Utara"): (2.02, 99.05),
    ("SUMATERA UTARA", "Toba Samosir"): (2.38, 99.18),
    ("SUMATERA BARAT", "Agam"): (-0.25, 100.15),
    ("SUMATERA BARAT", "Dharmasraya"): (-1.05, 101.55),
    ("SUMATERA BARAT", "Kepulauan Mentawai"): (-2.08, 99.60),
    ("SUMATERA BARAT", "Lima Puluh Kota"): (-0.05, 100.62),
    ("SUMATERA BARAT", "Padang Pariaman"): (-0.55, 100.22),
    ("SUMATERA BARAT", "Pasaman"): (0.35, 100.05),
    ("SUMATERA BARAT", "Pasaman Barat"): (0.18, 99.65),
    ("SUMATERA BARAT", "Pesisir Selatan"): (-1.45, 100.62),
    ("SUMATERA BARAT", "Sijunjung"): (-0.72, 100.98),
    ("SUMATERA BARAT", "Solok"): (-0.95, 100.78),
    ("SUMATERA BARAT", "Solok Selatan"): (-1.38, 101.22),
    ("SUMATERA BARAT", "Tanah Datar"): (-0.45, 100.58),
    ("RIAU", "Bengkalis"): (1.48, 102.12),
    ("RIAU", "Indragiri Hilir"): (-0.35, 103.15),
    ("RIAU", "Indragiri Hulu"): (-0.52, 102.32),
    ("RIAU", "Kampar"): (0.28, 101.18),
    ("RIAU", "Kepulauan Meranti"): (0.95, 102.72),
    ("RIAU", "Kuantan Singingi"): (-0.52, 101.52),
    ("RIAU", "Pelalawan"): (0.22, 102.15),
    ("RIAU", "Rokan Hilir"): (1.85, 100.82),
    ("RIAU", "Rokan Hulu"): (0.88, 100.48),
    ("RIAU", "Siak"): (0.85, 101.95),
    ("JAMBI", "Batang Hari"): (-1.75, 103.12),
    ("JAMBI", "Bungo"): (-1.52, 101.95),
    ("JAMBI", "Kerinci"): (-2.05, 101.42),
    ("JAMBI", "Merangin"): (-2.12, 102.15),
    ("JAMBI", "Muaro Jambi"): (-1.62, 103.82),
    ("JAMBI", "Sarolangun"): (-2.30, 102.68),
    ("JAMBI", "Tanjung Jabung Barat"): (-1.05, 103.18),
    ("JAMBI", "Tanjung Jabung Timur"): (-1.15, 104.05),
    ("JAMBI", "Tebo"): (-1.35, 102.35),
    ("SUMATERA SELATAN", "Banyu Asin"): (-2.75, 104.65),
    ("SUMATERA SELATAN", "Empat Lawang"): (-3.75, 102.92),
    ("SUMATERA SELATAN", "Lahat"): (-3.85, 103.52),
    ("SUMATERA SELATAN", "Muara Enim"): (-3.65, 103.82),
    ("SUMATERA SELATAN", "Musi Banyuasin"): (-2.55, 103.85),
    ("SUMATERA SELATAN", "Musi Rawas"): (-3.12, 103.15),
    ("SUMATERA SELATAN", "Musi Rawas Utara"): (-2.72, 102.82),
    ("SUMATERA SELATAN", "Ogan Ilir"): (-3.32, 104.62),
    ("SUMATERA SELATAN", "Ogan Komering Ilir"): (-3.35, 105.35),
    ("SUMATERA SELATAN", "Ogan Komering Ulu"): (-4.12, 104.05),
    ("SUMATERA SELATAN", "Ogan Komering Ulu Selatan"): (-4.55, 103.95),
    ("SUMATERA SELATAN", "Ogan Komering Ulu Timur"): (-3.95, 104.65),
    ("SUMATERA SELATAN", "Penukal Abab Lematang Ilir"): (-3.22, 103.95),
    ("BENGKULU", "Bengkulu Selatan"): (-4.38, 103.02),
    ("BENGKULU", "Bengkulu Tengah"): (-3.72, 102.42),
    ("BENGKULU", "Bengkulu Utara"): (-3.35, 102.05),
    ("BENGKULU", "Kaur"): (-4.68, 103.38),
    ("BENGKULU", "Kepahiang"): (-3.62, 102.58),
    ("BENGKULU", "Lebong"): (-3.12, 102.22),
    ("BENGKULU", "Mukomuko"): (-2.65, 101.28),
    ("BENGKULU", "Rejang Lebong"): (-3.45, 102.62),
    ("BENGKULU", "Seluma"): (-4.05, 102.65),
    ("LAMPUNG", "Lampung Barat"): (-5.05, 104.12),
    ("LAMPUNG", "Lampung Selatan"): (-5.65, 105.55),
    ("LAMPUNG", "Lampung Tengah"): (-4.85, 105.22),
    ("LAMPUNG", "Lampung Timur"): (-5.12, 105.68),
    ("LAMPUNG", "Lampung Utara"): (-4.82, 104.82),
    ("LAMPUNG", "Mesuji"): (-4.05, 105.35),
    ("LAMPUNG", "Pesawaran"): (-5.48, 105.12),
    ("LAMPUNG", "Pesisir Barat"): (-5.18, 103.95),
    ("LAMPUNG", "Pringsewu"): (-5.35, 104.95),
    ("LAMPUNG", "Tanggamus"): (-5.42, 104.62),
    ("LAMPUNG", "Tulang Bawang Barat"): (-4.48, 105.05),
    ("LAMPUNG", "Tulangbawang"): (-4.32, 105.45),
    ("LAMPUNG", "Way Kanan"): (-4.48, 104.52),
    ("KEPULAUAN BANGKA BELITUNG", "Bangka"): (-1.88, 105.95),
    ("KEPULAUAN BANGKA BELITUNG", "Bangka Barat"): (-1.95, 105.35),
    ("KEPULAUAN BANGKA BELITUNG", "Bangka Selatan"): (-2.75, 106.25),
    ("KEPULAUAN BANGKA BELITUNG", "Bangka Tengah"): (-2.42, 106.22),
    ("KEPULAUAN BANGKA BELITUNG", "Belitung"): (-2.85, 107.72),
    ("KEPULAUAN BANGKA BELITUNG", "Belitung Timur"): (-2.92, 108.12),
    ("KEPULAUAN RIAU", "Bintan"): (1.05, 104.48),
    ("KEPULAUAN RIAU", "Karimun"): (0.85, 103.42),
    ("KEPULAUAN RIAU", "Kepulauan Anambas"): (3.15, 106.22),
    ("KEPULAUAN RIAU", "Lingga"): (-0.20, 104.58),
    ("KEPULAUAN RIAU", "Natuna"): (3.95, 108.22),
    ("DKI JAKARTA", "Kepulauan Seribu"): (-5.65, 106.58),
    ("JAWA BARAT", "Bandung"): (-7.05, 107.62),
    ("JAWA BARAT", "Bandung Barat"): (-6.85, 107.42),
    ("JAWA BARAT", "Bekasi"): (-6.22, 107.12),
    ("JAWA BARAT", "Bogor"): (-6.55, 106.78),
    ("JAWA BARAT", "Ciamis"): (-7.32, 108.42),
    ("JAWA BARAT", "Cianjur"): (-7.02, 107.15),
    ("JAWA BARAT", "Cirebon"): (-6.75, 108.55),
    ("JAWA BARAT", "Garut"): (-7.35, 107.82),
    ("JAWA BARAT", "Indramayu"): (-6.42, 108.25),
    ("JAWA BARAT", "Karawang"): (-6.28, 107.35),
    ("JAWA BARAT", "Kuningan"): (-6.98, 108.55),
    ("JAWA BARAT", "Majalengka"): (-6.82, 108.25),
    ("JAWA BARAT", "Pangandaran"): (-7.65, 108.55),
    ("JAWA BARAT", "Purwakarta"): (-6.58, 107.45),
    ("JAWA BARAT", "Subang"): (-6.45, 107.75),
    ("JAWA BARAT", "Sukabumi"): (-7.05, 106.72),
    ("JAWA BARAT", "Sumedang"): (-6.82, 107.98),
    ("JAWA BARAT", "Tasikmalaya"): (-7.42, 108.15),
    ("JAWA TENGAH", "Banjarnegara"): (-7.38, 109.68),
    ("JAWA TENGAH", "Banyumas"): (-7.48, 109.18),
    ("JAWA TENGAH", "Batang"): (-7.02, 109.88),
    ("JAWA TENGAH", "Blora"): (-7.05, 111.38),
    ("JAWA TENGAH", "Boyolali"): (-7.52, 110.62),
    ("JAWA TENGAH", "Brebes"): (-7.05, 108.95),
    ("JAWA TENGAH", "Cilacap"): (-7.58, 108.98),
    ("JAWA TENGAH", "Demak"): (-6.92, 110.65),
    ("JAWA TENGAH", "Grobogan"): (-7.08, 110.92),
    ("JAWA TENGAH", "Jepara"): (-6.58, 110.75),
    ("JAWA TENGAH", "Karanganyar"): (-7.62, 111.02),
    ("JAWA TENGAH", "Kebumen"): (-7.65, 109.65),
    ("JAWA TENGAH", "Kendal"): (-7.02, 110.18),
    ("JAWA TENGAH", "Klaten"): (-7.68, 110.62),
    ("JAWA TENGAH", "Kudus"): (-6.80, 110.85),
    ("JAWA TENGAH", "Magelang"): (-7.48, 110.22),
    ("JAWA TENGAH", "Pati"): (-6.75, 111.05),
    ("JAWA TENGAH", "Pekalongan"): (-7.05, 109.62),
    ("JAWA TENGAH", "Pemalang"): (-7.05, 109.38),
    ("JAWA TENGAH", "Purbalingga"): (-7.35, 109.38),
    ("JAWA TENGAH", "Purworejo"): (-7.68, 109.98),
    ("JAWA TENGAH", "Rembang"): (-6.75, 111.42),
    ("JAWA TENGAH", "Semarang"): (-7.22, 110.45),
    ("JAWA TENGAH", "Sragen"): (-7.42, 111.02),
    ("JAWA TENGAH", "Sukoharjo"): (-7.68, 110.85),
    ("JAWA TENGAH", "Tegal"): (-7.05, 109.15),
    ("JAWA TENGAH", "Temanggung"): (-7.28, 110.15),
    ("JAWA TENGAH", "Wonogiri"): (-7.88, 110.98),
    ("JAWA TENGAH", "Wonosobo"): (-7.38, 109.92),
    ("D I YOGYAKARTA", "Bantul"): (-7.90, 110.35),
    ("D I YOGYAKARTA", "Gunung Kidul"): (-7.98, 110.62),
    ("D I YOGYAKARTA", "Kulon Progo"): (-7.82, 110.15),
    ("D I YOGYAKARTA", "Sleman"): (-7.70, 110.38),
    ("JAWA TIMUR", "Bangkalan"): (-7.05, 112.92),
    ("JAWA TIMUR", "Banyuwangi"): (-8.28, 114.22),
    ("JAWA TIMUR", "Blitar"): (-8.12, 112.22),
    ("JAWA TIMUR", "Bojonegoro"): (-7.22, 111.88),
    ("JAWA TIMUR", "Bondowoso"): (-7.92, 113.85),
    ("JAWA TIMUR", "Gresik"): (-7.15, 112.55),
    ("JAWA TIMUR", "Jember"): (-8.22, 113.65),
    ("JAWA TIMUR", "Jombang"): (-7.55, 112.25),
    ("JAWA TIMUR", "Kediri"): (-7.82, 112.08),
    ("JAWA TIMUR", "Lamongan"): (-7.12, 112.32),
    ("JAWA TIMUR", "Lumajang"): (-8.12, 113.18),
    ("JAWA TIMUR", "Madiun"): (-7.58, 111.62),
    ("JAWA TIMUR", "Magetan"): (-7.65, 111.35),
    ("JAWA TIMUR", "Malang"): (-8.12, 112.65),
    ("JAWA TIMUR", "Mojokerto"): (-7.55, 112.48),
    ("JAWA TIMUR", "Nganjuk"): (-7.58, 111.92),
    ("JAWA TIMUR", "Ngawi"): (-7.45, 111.38),
    ("JAWA TIMUR", "Pacitan"): (-8.15, 111.15),
    ("JAWA TIMUR", "Pamekasan"): (-7.12, 113.48),
    ("JAWA TIMUR", "Pasuruan"): (-7.72, 112.88),
    ("JAWA TIMUR", "Ponorogo"): (-7.92, 111.48),
    ("JAWA TIMUR", "Probolinggo"): (-7.85, 113.32),
    ("JAWA TIMUR", "Sampang"): (-7.12, 113.25),
    ("JAWA TIMUR", "Sidoarjo"): (-7.45, 112.68),
    ("JAWA TIMUR", "Situbondo"): (-7.75, 114.05),
    ("JAWA TIMUR", "Sumenep"): (-7.02, 113.88),
    ("JAWA TIMUR", "Trenggalek"): (-8.12, 111.68),
    ("JAWA TIMUR", "Tuban"): (-6.95, 111.95),
    ("JAWA TIMUR", "Tulungagung"): (-8.12, 111.92),
    ("BANTEN", "Lebak"): (-6.58, 106.22),
    ("BANTEN", "Pandeglang"): (-6.52, 105.82),
    ("BANTEN", "Serang"): (-6.15, 106.12),
    ("BANTEN", "Tangerang"): (-6.22, 106.52),
    ("BALI", "Badung"): (-8.58, 115.18),
    ("BALI", "Bangli"): (-8.32, 115.35),
    ("BALI", "Buleleng"): (-8.18, 114.95),
    ("BALI", "Gianyar"): (-8.48, 115.28),
    ("BALI", "Jembrana"): (-8.32, 114.65),
    ("BALI", "Karangasem"): (-8.38, 115.55),
    ("BALI", "Klungkung"): (-8.55, 115.42),
    ("BALI", "Tabanan"): (-8.45, 115.08),
    ("NUSA TENGGARA BARAT", "Bima"): (-8.55, 118.68),
    ("NUSA TENGGARA BARAT", "Dompu"): (-8.55, 118.35),
    ("NUSA TENGGARA BARAT", "Lombok Barat"): (-8.68, 116.12),
    ("NUSA TENGGARA BARAT", "Lombok Tengah"): (-8.72, 116.28),
    ("NUSA TENGGARA BARAT", "Lombok Timur"): (-8.58, 116.52),
    ("NUSA TENGGARA BARAT", "Lombok Utara"): (-8.35, 116.25),
    ("NUSA TENGGARA BARAT", "Sumbawa"): (-8.65, 117.35),
    ("NUSA TENGGARA BARAT", "Sumbawa Barat"): (-8.78, 116.85),
    ("NUSA TENGGARA TIMUR", "Alor"): (-8.28, 124.68),
    ("NUSA TENGGARA TIMUR", "Belu"): (-9.12, 124.95),
    ("NUSA TENGGARA TIMUR", "Ende"): (-8.75, 121.68),
    ("NUSA TENGGARA TIMUR", "Flores Timur"): (-8.35, 122.95),
    ("NUSA TENGGARA TIMUR", "Kupang"): (-9.98, 123.85),
    ("NUSA TENGGARA TIMUR", "Lembata"): (-8.42, 123.52),
    ("NUSA TENGGARA TIMUR", "Malaka"): (-9.55, 124.88),
    ("NUSA TENGGARA TIMUR", "Manggarai"): (-8.58, 120.48),
    ("NUSA TENGGARA TIMUR", "Manggarai Barat"): (-8.62, 120.02),
    ("NUSA TENGGARA TIMUR", "Manggarai Timur"): (-8.58, 120.75),
    ("NUSA TENGGARA TIMUR", "Nagekeo"): (-8.75, 121.25),
    ("NUSA TENGGARA TIMUR", "Ngada"): (-8.72, 121.02),
    ("NUSA TENGGARA TIMUR", "Rote Ndao"): (-10.72, 123.12),
    ("NUSA TENGGARA TIMUR", "Sabu Raijua"): (-10.52, 121.85),
    ("NUSA TENGGARA TIMUR", "Sikka"): (-8.65, 122.25),
    ("NUSA TENGGARA TIMUR", "Sumba Barat"): (-9.58, 119.42),
    ("NUSA TENGGARA TIMUR", "Sumba Barat Daya"): (-9.55, 119.12),
    ("NUSA TENGGARA TIMUR", "Sumba Tengah"): (-9.58, 119.65),
    ("NUSA TENGGARA TIMUR", "Sumba Timur"): (-9.85, 120.25),
    ("NUSA TENGGARA TIMUR", "Timor Tengah Selatan"): (-9.82, 124.35),
    ("NUSA TENGGARA TIMUR", "Timor Tengah Utara"): (-9.38, 124.55),
    ("KALIMANTAN BARAT", "Bengkayang"): (0.95, 109.45),
    ("KALIMANTAN BARAT", "Kapuas Hulu"): (0.85, 112.75),
    ("KALIMANTAN BARAT", "Kayong Utara"): (-1.15, 110.05),
    ("KALIMANTAN BARAT", "Ketapang"): (-1.85, 110.55),
    ("KALIMANTAN BARAT", "Kubu Raya"): (-0.25, 109.45),
    ("KALIMANTAN BARAT", "Landak"): (0.45, 109.75),
    ("KALIMANTAN BARAT", "Melawi"): (-0.55, 111.75),
    ("KALIMANTAN BARAT", "Mempawah"): (0.28, 109.12),
    ("KALIMANTAN BARAT", "Sambas"): (1.42, 109.28),
    ("KALIMANTAN BARAT", "Sanggau"): (0.25, 110.45),
    ("KALIMANTAN BARAT", "Sekadau"): (0.05, 110.95),
    ("KALIMANTAN BARAT", "Sintang"): (0.15, 111.75),
    ("KALIMANTAN TENGAH", "Barito Selatan"): (-1.85, 114.95),
    ("KALIMANTAN TENGAH", "Barito Timur"): (-2.02, 115.18),
    ("KALIMANTAN TENGAH", "Barito Utara"): (-0.95, 115.15),
    ("KALIMANTAN TENGAH", "Gunung Mas"): (-1.05, 113.65),
    ("KALIMANTAN TENGAH", "Kapuas"): (-2.25, 114.35),
    ("KALIMANTAN TENGAH", "Katingan"): (-1.75, 113.25),
    ("KALIMANTAN TENGAH", "Kotawaringin Barat"): (-2.45, 111.65),
    ("KALIMANTAN TENGAH", "Kotawaringin Timur"): (-2.15, 112.75),
    ("KALIMANTAN TENGAH", "Lamandau"): (-1.85, 111.35),
    ("KALIMANTAN TENGAH", "Murung Raya"): (-0.35, 114.35),
    ("KALIMANTAN TENGAH", "Pulang Pisau"): (-2.75, 114.15),
    ("KALIMANTAN TENGAH", "Seruyan"): (-2.35, 112.25),
    ("KALIMANTAN TENGAH", "Sukamara"): (-2.65, 111.18),
    ("KALIMANTAN SELATAN", "Balangan"): (-2.32, 115.58),
    ("KALIMANTAN SELATAN", "Banjar"): (-3.32, 115.05),
    ("KALIMANTAN SELATAN", "Barito Kuala"): (-3.05, 114.65),
    ("KALIMANTAN SELATAN", "Hulu Sungai Selatan"): (-2.75, 115.22),
    ("KALIMANTAN SELATAN", "Hulu Sungai Tengah"): (-2.58, 115.42),
    ("KALIMANTAN SELATAN", "Hulu Sungai Utara"): (-2.45, 115.18),
    ("KALIMANTAN SELATAN", "Kota Baru"): (-2.95, 116.05),
    ("KALIMANTAN SELATAN", "Tabalong"): (-1.95, 115.48),
    ("KALIMANTAN SELATAN", "Tanah Bumbu"): (-3.45, 115.75),
    ("KALIMANTAN SELATAN", "Tanah Laut"): (-3.85, 114.85),
    ("KALIMANTAN SELATAN", "Tapin"): (-2.95, 115.05),
    ("KALIMANTAN TIMUR", "Berau"): (1.85, 117.35),
    ("KALIMANTAN TIMUR", "Kutai Barat"): (-0.25, 115.65),
    ("KALIMANTAN TIMUR", "Kutai Kartanegara"): (-0.35, 116.65),
    ("KALIMANTAN TIMUR", "Kutai Timur"): (0.75, 117.25),
    ("KALIMANTAN TIMUR", "Mahakam Ulu"): (0.75, 114.85),
    ("KALIMANTAN TIMUR", "Paser"): (-1.65, 116.15),
    ("KALIMANTAN TIMUR", "Penajam Paser Utara"): (-1.25, 116.65),
    ("KALIMANTAN UTARA", "Bulungan"): (2.85, 117.15),
    ("KALIMANTAN UTARA", "Malinau"): (2.85, 115.85),
    ("KALIMANTAN UTARA", "Nunukan"): (3.85, 116.65),
    ("KALIMANTAN UTARA", "Tana Tidung"): (3.55, 117.15),
    ("SULAWESI UTARA", "Bolaang Mongondow"): (0.75, 124.15),
    ("SULAWESI UTARA", "Bolaang Mongondow Selatan"): (0.42, 123.95),
    ("SULAWESI UTARA", "Bolaang Mongondow Timur"): (0.72, 124.55),
    ("SULAWESI UTARA", "Bolaang Mongondow Utara"): (0.85, 123.45),
    ("SULAWESI UTARA", "Kepulauan Sangihe"): (3.55, 125.55),
    ("SULAWESI UTARA", "Kepulauan Talaud"): (4.25, 126.78),
    ("SULAWESI UTARA", "Minahasa"): (1.22, 124.88),
    ("SULAWESI UTARA", "Minahasa Selatan"): (1.05, 124.55),
    ("SULAWESI UTARA", "Minahasa Tenggara"): (1.02, 124.78),
    ("SULAWESI UTARA", "Minahasa Utara"): (1.45, 124.98),
    ("SULAWESI UTARA", "Siau Tagulandang Biaro"): (2.68, 125.38),
    ("SULAWESI TENGAH", "Banggai"): (-1.05, 122.75),
    ("SULAWESI TENGAH", "Banggai Kepulauan"): (-1.35, 123.25),
    ("SULAWESI TENGAH", "Banggai Laut"): (-1.62, 123.48),
    ("SULAWESI TENGAH", "Buol"): (0.95, 121.35),
    ("SULAWESI TENGAH", "Donggala"): (-0.45, 119.85),
    ("SULAWESI TENGAH", "Morowali"): (-2.25, 121.75),
    ("SULAWESI TENGAH", "Morowali Utara"): (-1.75, 121.35),
    ("SULAWESI TENGAH", "Parigi Moutong"): (-0.35, 120.25),
    ("SULAWESI TENGAH", "Poso"): (-1.55, 120.65),
    ("SULAWESI TENGAH", "Sigi"): (-1.35, 119.95),
    ("SULAWESI TENGAH", "Tojo Una-Una"): (-1.15, 121.55),
    ("SULAWESI TENGAH", "Toli-Toli"): (1.05, 120.85),
    ("SULAWESI SELATAN", "Bantaeng"): (-5.48, 119.98),
    ("SULAWESI SELATAN", "Barru"): (-4.42, 119.65),
    ("SULAWESI SELATAN", "Bone"): (-4.65, 120.15),
    ("SULAWESI SELATAN", "Bulukumba"): (-5.45, 120.22),
    ("SULAWESI SELATAN", "Enrekang"): (-3.52, 119.85),
    ("SULAWESI SELATAN", "Gowa"): (-5.28, 119.65),
    ("SULAWESI SELATAN", "Jeneponto"): (-5.62, 119.72),
    ("SULAWESI SELATAN", "Kepulauan Selayar"): (-6.15, 120.48),
    ("SULAWESI SELATAN", "Luwu"): (-3.15, 120.22),
    ("SULAWESI SELATAN", "Luwu Timur"): (-2.55, 121.15),
    ("SULAWESI SELATAN", "Luwu Utara"): (-2.45, 120.25),
    ("SULAWESI SELATAN", "Maros"): (-4.98, 119.68),
    ("SULAWESI SELATAN", "Pangkajene Dan Kepulauan"): (-4.78, 119.58),
    ("SULAWESI SELATAN", "Pinrang"): (-3.75, 119.62),
    ("SULAWESI SELATAN", "Sidenreng Rappang"): (-3.88, 119.95),
    ("SULAWESI SELATAN", "Sinjai"): (-5.18, 120.15),
    ("SULAWESI SELATAN", "Soppeng"): (-4.32, 119.88),
    ("SULAWESI SELATAN", "Takalar"): (-5.42, 119.45),
    ("SULAWESI SELATAN", "Tana Toraja"): (-3.12, 119.78),
    ("SULAWESI SELATAN", "Toraja Utara"): (-2.92, 119.88),
    ("SULAWESI SELATAN", "Wajo"): (-4.05, 120.15),
    ("SULAWESI TENGGARA", "Bombana"): (-4.65, 121.85),
    ("SULAWESI TENGGARA", "Buton"): (-5.32, 122.85),
    ("SULAWESI TENGGARA", "Buton Selatan"): (-5.58, 122.68),
    ("SULAWESI TENGGARA", "Buton Tengah"): (-5.28, 122.45),
    ("SULAWESI TENGGARA", "Buton Utara"): (-4.82, 122.95),
    ("SULAWESI TENGGARA", "Kolaka"): (-4.15, 121.58),
    ("SULAWESI TENGGARA", "Kolaka Timur"): (-3.95, 121.85),
    ("SULAWESI TENGGARA", "Kolaka Utara"): (-3.25, 121.05),
    ("SULAWESI TENGGARA", "Konawe"): (-3.85, 122.05),
    ("SULAWESI TENGGARA", "Konawe Kepulauan"): (-4.12, 123.08),
    ("SULAWESI TENGGARA", "Konawe Selatan"): (-4.28, 122.45),
    ("SULAWESI TENGGARA", "Konawe Utara"): (-3.45, 122.15),
    ("SULAWESI TENGGARA", "Muna"): (-4.95, 122.58),
    ("SULAWESI TENGGARA", "Muna Barat"): (-4.82, 122.38),
    ("SULAWESI TENGGARA", "Wakatobi"): (-5.32, 123.58),
    ("GORONTALO", "Boalemo"): (0.62, 122.35),
    ("GORONTALO", "Bone Bolango"): (0.55, 123.25),
    ("GORONTALO", "Gorontalo"): (0.68, 122.85),
    ("GORONTALO", "Gorontalo Utara"): (0.85, 122.65),
    ("GORONTALO", "Pohuwato"): (0.65, 121.75),
    ("SULAWESI BARAT", "Majene"): (-3.25, 118.95),
    ("SULAWESI BARAT", "Mamasa"): (-2.95, 119.35),
    ("SULAWESI BARAT", "Mamuju"): (-2.45, 119.15),
    ("SULAWESI BARAT", "Mamuju Tengah"): (-1.95, 119.35),
    ("SULAWESI BARAT", "Mamuju Utara"): (-1.35, 119.45),
    ("SULAWESI BARAT", "Polewali Mandar"): (-3.32, 119.25),
    ("MALUKU", "Buru"): (-3.35, 126.65),
    ("MALUKU", "Buru Selatan"): (-3.68, 126.45),
    ("MALUKU", "Kepulauan Aru"): (-6.15, 134.45),
    ("MALUKU", "Maluku Barat Daya"): (-7.85, 126.65),
    ("MALUKU", "Maluku Tengah"): (-3.15, 129.15),
    ("MALUKU", "Maluku Tenggara"): (-5.75, 132.75),
    ("MALUKU", "Maluku Tenggara Barat"): (-7.65, 131.45),
    ("MALUKU", "Seram Bagian Barat"): (-3.15, 128.35),
    ("MALUKU", "Seram Bagian Timur"): (-3.45, 130.55),
    ("MALUKU UTARA", "Halmahera Barat"): (1.25, 127.55),
    ("MALUKU UTARA", "Halmahera Selatan"): (-0.55, 127.85),
    ("MALUKU UTARA", "Halmahera Tengah"): (0.45, 128.25),
    ("MALUKU UTARA", "Halmahera Timur"): (1.15, 128.45),
    ("MALUKU UTARA", "Halmahera Utara"): (1.75, 127.85),
    ("MALUKU UTARA", "Kepulauan Sula"): (-1.85, 125.85),
    ("MALUKU UTARA", "Pulau Morotai"): (2.25, 128.45),
    ("MALUKU UTARA", "Pulau Taliabu"): (-1.82, 124.78),
    ("PAPUA", "Biak Numfor"): (-1.02, 136.05),
    ("PAPUA", "Jayapura"): (-2.75, 140.15),
    ("PAPUA", "Keerom"): (-3.25, 140.65),
    ("PAPUA", "Kepulauan Yapen"): (-1.78, 136.25),
    ("PAPUA", "Mamberamo Raya"): (-2.35, 137.85),
    ("PAPUA", "Sarmi"): (-2.15, 138.95),
    ("PAPUA", "Supiori"): (-0.75, 135.55),
    ("PAPUA", "Waropen"): (-2.55, 136.65),
    ("PAPUA BARAT", "Fakfak"): (-2.92, 132.45),
    ("PAPUA BARAT", "Kaimana"): (-3.55, 133.75),
    ("PAPUA BARAT", "Manokwari"): (-0.88, 133.95),
    ("PAPUA BARAT", "Manokwari Selatan"): (-1.35, 134.05),
    ("PAPUA BARAT", "Pegunungan Arfak"): (-1.15, 133.75),
    ("PAPUA BARAT", "Teluk Bintuni"): (-2.15, 133.45),
    ("PAPUA BARAT", "Teluk Wondama"): (-2.65, 134.45),
    ("PAPUA SELATAN", "Asmat"): (-5.45, 138.45),
    ("PAPUA SELATAN", "Boven Digoel"): (-5.85, 140.35),
    ("PAPUA SELATAN", "Mappi"): (-6.45, 139.35),
    ("PAPUA SELATAN", "Merauke"): (-7.85, 140.35),
    ("PAPUA TENGAH", "Deiyai"): (-3.95, 136.25),
    ("PAPUA TENGAH", "Dogiyai"): (-3.95, 135.75),
    ("PAPUA TENGAH", "Intan Jaya"): (-3.55, 136.85),
    ("PAPUA TENGAH", "Mimika"): (-4.55, 136.85),
    ("PAPUA TENGAH", "Nabire"): (-3.38, 135.52),
    ("PAPUA TENGAH", "Paniai"): (-3.85, 136.45),
    ("PAPUA TENGAH", "Puncak"): (-3.85, 137.45),
    ("PAPUA TENGAH", "Puncak Jaya"): (-3.68, 137.85),
    ("PAPUA PEGUNUNGAN", "Jayawijaya"): (-4.05, 138.95),
    ("PAPUA PEGUNUNGAN", "Lanny Jaya"): (-3.92, 138.35),
    ("PAPUA PEGUNUNGAN", "Mamberamo Tengah"): (-3.65, 138.75),
    ("PAPUA PEGUNUNGAN", "Nduga"): (-4.35, 138.25),
    ("PAPUA PEGUNUNGAN", "Pegunungan Bintang"): (-4.45, 140.45),
    ("PAPUA PEGUNUNGAN", "Tolikara"): (-3.55, 138.45),
    ("PAPUA PEGUNUNGAN", "Yahukimo"): (-4.45, 139.45),
    ("PAPUA PEGUNUNGAN", "Yalimo"): (-3.85, 139.35),
    ("PAPUA BARAT DAYA", "Maybrat"): (-1.35, 132.35),
    ("PAPUA BARAT DAYA", "Raja Ampat"): (-0.55, 130.65),
    ("PAPUA BARAT DAYA", "Sorong"): (-1.15, 131.45),
    ("PAPUA BARAT DAYA", "Sorong Selatan"): (-1.65, 132.15),
    ("PAPUA BARAT DAYA", "Tambrauw"): (-0.75, 132.45),
}

NAMA_FITUR = {
    "uhh": "Angka Harapan Hidup",
    "lpk": "Ekonomi per Penduduk",
    "rls_p": "Lama Sekolah Perempuan",
    "rls_l": "Lama Sekolah Laki-laki",
    "tpak_l": "Partisipasi Kerja Laki-laki",
    "tpak_p": "Partisipasi Kerja Perempuan",
}

@st.cache_data
def load_and_score():
    with open("model_p0_2026.json", "r", encoding="utf-8") as f:
        model = json.load(f)

    csv_path = (
        "tabel_referensi_2025_prototype_7fitur.csv"
        if os.path.exists("tabel_referensi_2025_prototype_7fitur.csv")
        else "tabel_referensi_2025_prototype.csv"
    )
    df = pd.read_csv(csv_path)

    c = model["coefficients"]
    m = model["median_imputation"]
    margins = model["interval_80"]["margins"]
    papua_list = set(model["interval_80"]["papua_provinces"])

    for col in ["miskin", "uhh", "rls_p", "tpak_l", "tpak_p", "rls_l"]:
        if col not in df.columns:
            df[col] = m[col]
        else:
            df[col] = df[col].fillna(m[col])

    lpk_val = np.where(df["pdrb_pk"] > 0, np.log(df["pdrb_pk"]), m["lpk"])
    pred = (
        model["intercept"]
        + df["miskin"] * c["miskin"]
        + df["uhh"] * c["uhh"]
        + lpk_val * c["lpk"]
        + df["rls_p"] * c["rls_p"]
        + df["tpak_l"] * c["tpak_l"]
        + df["tpak_p"] * c["tpak_p"]
        + df["rls_l"] * c["rls_l"]
    ).clip(lower=0)

    df["pred_2026"] = np.round(pred, 2)
    df["kelompok"] = np.where(df["prov"].str.upper().str.strip().isin(papua_list), "Tanah Papua", "Luar Papua")
    margin_arr = np.where(df["kelompok"] == "Tanah Papua", margins["Papua"], margins["Non-Papua"])
    df["lower_80"] = np.round(np.maximum(0.0, pred - margin_arr), 2)
    df["upper_80"] = np.round(pred + margin_arr, 2)
    df["pdrb_juta"] = np.round(df["pdrb_pk"] / 1000.0, 1)

    # Hitung indikator sosial-ekonomi yang paling tertinggal dibanding nilai tengah nasional
    feat_series = {
        "uhh": df["uhh"],
        "lpk": pd.Series(lpk_val, index=df.index),
        "rls_p": df["rls_p"],
        "rls_l": df["rls_l"],
        "tpak_l": df["tpak_l"],
        "tpak_p": df["tpak_p"],
    }
    efek_df = pd.DataFrame({
        k: (s - s.median()) * c[k] for k, s in feat_series.items()
    })
    top_col = efek_df.idxmax(axis=1)
    top_val = efek_df.max(axis=1)

    df["faktor_utama"] = [
        f"{NAMA_FITUR[col]} (+{val:.2f} poin dari nilai tengah)"
        if val > 0.01
        else "Semua faktor sosial-ekonomi di atas nilai tengah nasional"
        for col, val in zip(top_col, top_val)
    ]

    # Sematkan koordinat & kategori warna 4 tingkat
    coords = [COORDS.get((r["prov"], r["wil"]), (-2.5, 118.0)) for _, r in df.iterrows()]
    df["lat"] = [pt[0] for pt in coords]
    df["lon"] = [pt[1] for pt in coords]

    def classify_risk(val):
        if val < 7.0:
            return "Rendah (< 7%)", [37, 99, 235, 215]          # Biru
        elif val < 12.0:
            return "Sedang (7% - 12%)", [22, 163, 74, 215]      # Hijau
        elif val < 20.0:
            return "Tinggi (12% - 20%)", [234, 179, 8, 225]     # Kuning
        else:
            return "Sangat Tinggi (> 20%)", [220, 38, 38, 230]   # Merah

    classified = [classify_risk(v) for v in df["pred_2026"]]
    df["kategori"] = [x[0] for x in classified]
    df["color"] = [x[1] for x in classified]
    df["radius"] = (14000 + df["pred_2026"] * 800).astype(float)

    return model, df

model, df = load_and_score()

def predict_single(prov, inputs):
    c = model["coefficients"]
    m = model["median_imputation"]
    margins = model["interval_80"]["margins"]
    raw_lpk = np.log(inputs["pdrb_pk"]) if inputs["pdrb_pk"] > 0 else m["lpk"]

    pred = max(0.0, float(
        model["intercept"]
        + inputs["miskin"] * c["miskin"]
        + inputs["uhh"] * c["uhh"]
        + raw_lpk * c["lpk"]
        + inputs["rls_p"] * c["rls_p"]
        + inputs["tpak_l"] * c["tpak_l"]
        + inputs["tpak_p"] * c["tpak_p"]
        + inputs["rls_l"] * c["rls_l"]
    ))
    is_papua = str(prov).upper().strip() in model["interval_80"]["papua_provinces"]
    kelompok = "Tanah Papua" if is_papua else "Luar Papua"
    margin = margins["Papua"] if is_papua else margins["Non-Papua"]
    return {
        "p0_2025": round(inputs["miskin"], 2),
        "p0_2026": round(pred, 2),
        "perubahan": round(pred - inputs["miskin"], 2),
        "kelompok": kelompok,
        "lower_80": round(max(0.0, pred - margin), 2),
        "upper_80": round(pred + margin, 2),
        "margin": round(margin, 2)
    }

# --- HEADER & RINGKASAN NASIONAL ---
st.title("Peta Prediksi Tingkat Kemiskinan Kabupaten 2026")
st.caption("Arahkan kursor ke titik kabupaten di peta untuk melihat angka prediksi & faktor sosial-ekonomi paling tertinggal • 416 Kabupaten")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Rata-rata Kemiskinan 2025", f"{df['miskin'].mean():.2f}%")
k2.metric(
    "Prediksi Rata-rata 2026",
    f"{df['pred_2026'].mean():.2f}%",
    f"{(df['pred_2026'].mean() - df['miskin'].mean()):+.2f} poin",
    delta_color="inverse"
)
k3.metric("Nilai Tengah Kemiskinan 2026", f"{df['pred_2026'].median():.2f}%")
k4.metric("Nilai Tengah Ekonomi/Penduduk", f"Rp {df['pdrb_juta'].median():.1f} Jt/thn")

tab_map, tab_rank, tab_sim = st.tabs([
    "Peta Sebaran Interaktif",
    "Wilayah Ekstrem & Paradoks",
    "Simulasi & Data Lengkap"
])

with tab_map:
    f1, f2 = st.columns([1.4, 1])
    kat_opsi = [
        "Semua Tingkat Kemiskinan (416)",
        "Sangat Tinggi (> 20%)",
        "Tinggi (12% - 20%)",
        "Sedang (7% - 12%)",
        "Rendah (< 7%)"
    ]
    sel_kat = f1.selectbox("Filter Tingkat Kemiskinan 2026", kat_opsi)
    sel_prov_map = f2.selectbox("Fokus Provinsi", ["Seluruh Indonesia"] + sorted(df["prov"].unique().tolist()))

    map_df = df.copy()
    if sel_kat != "Semua Tingkat Kemiskinan (416)":
        map_df = map_df[map_df["kategori"] == sel_kat]
    if sel_prov_map != "Seluruh Indonesia":
        map_df = map_df[map_df["prov"] == sel_prov_map]

    st.markdown(
        """
        <div style="display:flex; flex-wrap:wrap; gap:16px; margin-bottom:10px; font-size:13px;">
            <span><span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#2563eb;margin-right:6px;"></span><b>Rendah</b> (&lt; 7%)</span>
            <span><span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#16a34a;margin-right:6px;"></span><b>Sedang</b> (7% – 12%)</span>
            <span><span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#eab308;margin-right:6px;"></span><b>Tinggi</b> (12% – 20%)</span>
            <span><span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#dc2626;margin-right:6px;"></span><b>Sangat Tinggi</b> (&gt; 20%)</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    center_lat = float(map_df["lat"].mean()) if len(map_df) > 0 else -2.5
    center_lon = float(map_df["lon"].mean()) if len(map_df) > 0 else 118.0
    zoom_lvl = 6.2 if sel_prov_map != "Seluruh Indonesia" else 4.1

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df[["wil", "prov", "kategori", "miskin", "pred_2026", "lower_80", "upper_80", "pdrb_juta", "faktor_utama", "lat", "lon", "color", "radius"]],
        get_position="[lon, lat]",
        get_fill_color="color",
        get_line_color=[255, 255, 255, 200],
        line_width_min_pixels=1,
        stroked=True,
        get_radius="radius",
        radius_min_pixels=5,
        radius_max_pixels=22,
        pickable=True,
        auto_highlight=True
    )

    tooltip = {
        "html": (
            "<b>{wil}</b> ({prov})<br/>"
            "Kategori: <b>{kategori}</b><br/>"
            "Prediksi Kemiskinan 2026: <b>{pred_2026}%</b> (Tahun 2025: {miskin}%)<br/>"
            "Perkiraan Rentang Wajar: {lower_80}% – {upper_80}%<br/>"
            "Ekonomi per Penduduk: Rp {pdrb_juta} Jt/tahun<br/>"
            "Faktor Paling Tertinggal: <b>{faktor_utama}</b>"
        ),
        "style": {
            "backgroundColor": "#0f172a",
            "color": "#f8fafc",
            "fontSize": "12px",
            "padding": "8px 10px",
            "borderRadius": "6px"
        }
    }

    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=pdk.ViewState(
                latitude=center_lat,
                longitude=center_lon,
                zoom=zoom_lvl,
                pitch=0
            ),
            tooltip=tooltip
        ),
        use_container_width=True,
        height=520
    )
    st.caption(
        "Cara baca: 'Faktor Paling Tertinggal' menunjukkan kondisi sosial-ekonomi (seperti pendidikan, kesehatan, atau lapangan kerja) "
        "yang paling tertinggal dibanding kondisi umum kabupaten di Indonesia, di luar pengaruh angka kemiskinan tahun sebelumnya."
    )

with tab_rank:
    st.markdown("**5 Kabupaten dengan Prediksi Kemiskinan Tertinggi**")
    st.dataframe(
        df.nlargest(5, "pred_2026")[["wil", "prov", "pred_2026", "faktor_utama"]].rename(
            columns={"wil": "Kabupaten", "prov": "Provinsi", "pred_2026": "Prediksi 2026 (%)", "faktor_utama": "Faktor Paling Tertinggal"}
        ),
        use_container_width=True, hide_index=True
    )

    c_lo, c_anom = st.columns(2)
    with c_lo:
        st.markdown("**5 Kabupaten dengan Prediksi Kemiskinan Terendah**")
        st.dataframe(
            df.nsmallest(5, "pred_2026")[["wil", "prov", "pred_2026", "faktor_utama"]].rename(
                columns={"wil": "Kabupaten", "prov": "Provinsi", "pred_2026": "Prediksi 2026 (%)", "faktor_utama": "Faktor Paling Tertinggal"}
            ),
            use_container_width=True, hide_index=True
        )
    with c_anom:
        st.markdown("**5 Wilayah Paradoks (Ekonomi Tinggi, Kemiskinan Tetap Tinggi)**")
        med_p0 = df["pred_2026"].median()
        st.dataframe(
            df[df["pred_2026"] > med_p0].nlargest(5, "pdrb_juta")[["wil", "pdrb_juta", "pred_2026", "faktor_utama"]].rename(
                columns={"wil": "Kabupaten", "pdrb_juta": "Ekonomi/Penduduk (Jt)", "pred_2026": "Prediksi 2026 (%)", "faktor_utama": "Faktor Paling Tertinggal"}
            ),
            use_container_width=True, hide_index=True
        )

    st.divider()
    st.markdown("**Perbandingan Ekonomi per Penduduk (Juta Rp/tahun) vs Prediksi Kemiskinan 2026 (%)**")
    st.scatter_chart(df, x="pdrb_juta", y="pred_2026", color="kelompok", height=340)

with tab_sim:
    SLIDER_KEYS = ["in_miskin", "in_uhh", "in_pdrb", "in_rls_p", "in_rls_l", "in_tpak_l", "in_tpak_p"]
    def reset_sliders():
        for k in SLIDER_KEYS:
            st.session_state.pop(k, None)

    c1, c2, c3 = st.columns([1.5, 1.5, 0.7])
    sel_prov = c1.selectbox("Filter Provinsi", ["Semua Provinsi"] + sorted(df["prov"].unique().tolist()), on_change=reset_sliders)
    sub_df = df if sel_prov == "Semua Provinsi" else df[df["prov"] == sel_prov]
    sel_wil = c2.selectbox("Pilih Kabupaten", sorted(sub_df["wil"].unique().tolist()), on_change=reset_sliders)
    c3.write("")
    c3.write("")
    c3.button("Reset 2025", on_click=reset_sliders, use_container_width=True)

    row = df[df["wil"] == sel_wil].iloc[0]
    st.info(f"**Faktor Sosial-Ekonomi Paling Tertinggal ({row['wil']}):** {row['faktor_utama']}")

    s1, s2, s3, s4 = st.columns(4)
    in_miskin = s1.slider("Kemiskinan Tahun 2025 (%)", 0.5, 50.0, float(row["miskin"]), 0.05, key="in_miskin")
    in_uhh = s2.slider("Angka Harapan Hidup (tahun)", 60.0, 80.0, float(row["uhh"]), 0.05, key="in_uhh")
    in_pdrb = s3.number_input("Ekonomi per Penduduk (ribu Rp)", 1000.0, 1500000.0, float(row["pdrb_pk"]), 500.0, key="in_pdrb")
    in_rls_p = s4.slider("Lama Sekolah Perempuan (thn)", 1.0, 15.0, float(row["rls_p"]), 0.05, key="in_rls_p")

    s5, s6, s7, _ = st.columns(4)
    in_rls_l = s5.slider("Lama Sekolah Laki-laki (thn)", 1.0, 15.0, float(row["rls_l"]), 0.05, key="in_rls_l")
    in_tpak_l = s6.slider("Partisipasi Kerja Laki-laki (%)", 50.0, 100.0, float(row["tpak_l"]), 0.1, key="in_tpak_l")
    in_tpak_p = s7.slider("Partisipasi Kerja Perempuan (%)", 20.0, 95.0, float(row["tpak_p"]), 0.1, key="in_tpak_p")

    res = predict_single(row["prov"], {
        "miskin": in_miskin, "uhh": in_uhh, "pdrb_pk": in_pdrb,
        "rls_p": in_rls_p, "rls_l": in_rls_l, "tpak_l": in_tpak_l, "tpak_p": in_tpak_p
    })

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kemiskinan Tahun 2025", f"{res['p0_2025']:.2f}%")
    m2.metric("Hasil Simulasi 2026", f"{res['p0_2026']:.2f}%", f"{res['perubahan']:+.2f} poin", delta_color="inverse")
    m3.metric("Perkiraan Rentang Wajar", f"{res['lower_80']:.2f}% – {res['upper_80']:.2f}%", f"±{res['margin']:.2f} poin")
    m4.metric("Akurasi Historis", str(row.get("zona", "-")), f"Rata-rata meleset: {row.get('mae_kab', 0):.2f} poin")

    st.divider()
    st.dataframe(
        df[["wil", "prov", "kategori", "pdrb_juta", "miskin", "pred_2026", "faktor_utama"]].rename(columns={
            "wil": "Kabupaten", "prov": "Provinsi", "kategori": "Kategori",
            "pdrb_juta": "Ekonomi/Penduduk (Jt)", "miskin": "Kemiskinan 2025 (%)",
            "pred_2026": "Prediksi 2026 (%)", "faktor_utama": "Faktor Paling Tertinggal"
        }),
        use_container_width=True, hide_index=True, height=340
    )
