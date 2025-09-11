import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================
# 1. Cargar dataset
# ============================
file_path = "Biodiversidata_1.0.1.csv"  # ajustar si el archivo está en otra ruta
df = pd.read_csv(file_path, low_memory=False)

# ============================
# 2. Clasificación geográfica por macroregión (más categorías)
# ============================
def asignar_region(lat, lon):
    if pd.isna(lat) or pd.isna(lon):
        return "Desconocido"
    if lat > -32.5:
        zona_lat = "Norte"
    elif lat > -34.0:
        zona_lat = "Centro"
    else:
        zona_lat = "Sur"
    if lon <= -56.5:
        zona_lon = "Oeste"
    elif lon <= -55.5:
        zona_lon = "Centro-Oeste"
    else:
        zona_lon = "Este"
    return f"{zona_lat}-{zona_lon}"

df["region_macro"] = df.apply(lambda row: asignar_region(row["decimalLatitude"], row["decimalLongitude"]), axis=1)

# ============================
# 3. Clasificación aproximada por departamentos
# ============================
def asignar_departamento(lat, lon):
    if pd.isna(lat) or pd.isna(lon):
        return "Desconocido"
    if -35.2 <= lat <= -34.7 and -56.5 <= lon <= -56.0:
        return "Montevideo"
    elif -34.9 <= lat <= -34.3 and -56.5 <= lon <= -55.5:
        return "Canelones"
    elif -34.7 <= lat <= -34.0 and -55.8 <= lon <= -53.5:
        return "Rocha"
    elif -31.6 <= lat <= -30.8 and -55.8 <= lon <= -55.0:
        return "Rivera"
    elif -30.7 <= lat <= -30.0 and -57.7 <= lon <= -56.8:
        return "Artigas"
    elif -33.7 <= lat <= -33.0 and -58.5 <= lon <= -57.5:
        return "Soriano"
    elif -34.5 <= lat <= -33.8 and -57.8 <= lon <= -56.8:
        return "Colonia"
    elif -34.5 <= lat <= -33.8 and -55.8 <= lon <= -54.8:
        return "Maldonado"
    elif -33.8 <= lat <= -33.0 and -56.5 <= lon <= -55.5:
        return "San José"
    elif -34.2 <= lat <= -33.5 and -55.0 <= lon <= -54.0:
        return "Lavalleja"
    else:
        return "Otros"

df["departamento"] = df.apply(lambda row: asignar_departamento(row["decimalLatitude"], row["decimalLongitude"]), axis=1)

# ============================
# 4. Agrupación refinada de departamentos (≥1% + top 10)
# ============================
dep_counts = df['departamento'].value_counts()
dep_perc = dep_counts / dep_counts.sum() * 100
main_deps = dep_perc[dep_perc >= 1].index.tolist()
if len(main_deps) < 10:
    additional_deps = dep_perc.sort_values(ascending=False).index.tolist()
    for dep in additional_deps:
        if dep not in main_deps:
            main_deps.append(dep)
        if len(main_deps) >= 10:
            break
df['departamento_grouped'] = df['departamento'].apply(lambda x: x if x in main_deps else 'Otros')
dep_counts_grouped = df['departamento_grouped'].value_counts()
dep_perc_grouped = (dep_counts_grouped / dep_counts_grouped.sum() * 100).round(2)

# ============================
# 5. Visualizaciones
# ============================
sns.set(style="whitegrid")
plt.figure(figsize=(16, 12))

# 5.1 Distribución por clase biológica
plt.subplot(2, 2, 1)
class_counts = df['class'].value_counts().head(10)
sns.barplot(x=class_counts.values, y=class_counts.index, palette="viridis")
plt.title("Distribución de registros por Clase")
plt.xlabel("Número de registros")
plt.ylabel("Clase")

# 5.2 Top 10 familias
plt.subplot(2, 2, 2)
family_counts = df['family'].value_counts().head(10)
sns.barplot(x=family_counts.values, y=family_counts.index, palette="magma")
plt.title("Top 10 Familias con más registros")
plt.xlabel("Número de registros")
plt.ylabel("Familia")

# 5.3 Mapa de dispersión geográfico (muestra 5000 registros)
plt.subplot(2, 2, 3)
sample_df = df.sample(5000, random_state=42)
unique_deps = df['departamento_grouped'].unique()
palette = sns.color_palette("tab20", n_colors=len(unique_deps))

sns.scatterplot(
    x='decimalLongitude',
    y='decimalLatitude',
    data=sample_df,
    alpha=0.7,
    s=50,
    hue='departamento_grouped',
    palette=palette
)

handles, labels = plt.gca().get_legend_handles_labels()
legend_items = []
for lbl, hndl in zip(labels, handles):
    if lbl in dep_perc_grouped:
        legend_items.append((lbl, hndl, dep_perc_grouped[lbl]))
    else:
        legend_items.append((lbl, hndl, 0))
legend_items.sort(key=lambda x: x[2], reverse=True)
new_labels = [f"{lbl} ({perc}%)" for lbl, _, perc in legend_items]
new_handles = [hndl for _, hndl, _ in legend_items]
plt.legend(new_handles, new_labels, title='Departamento', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.title('Mapa de registros geográficos (muestra 5000, % por Departamento)')
plt.xlabel('Longitud')
plt.ylabel('Latitud')

plt.tight_layout()
plt.show()

# ============================
# 5.4 Heatmap de diversidad relativa por Clase y Departamento
# ============================
diversity = df.groupby(['departamento_grouped', 'class'])['scientificName'].nunique().reset_index()
heatmap_data = diversity.pivot(index='class', columns='departamento_grouped', values='scientificName').fillna(0)

# Convertir a porcentaje dentro de cada departamento
heatmap_perc = heatmap_data.div(heatmap_data.sum(axis=0), axis=1) * 100

plt.figure(figsize=(14, 8))
sns.heatmap(
    heatmap_perc,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    cbar_kws={'label': 'Porcentaje de especies únicas por departamento'}
)
plt.title("Diversidad relativa de especies por Clase y Departamento")
plt.xlabel("Departamento")
plt.ylabel("Clase")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()
