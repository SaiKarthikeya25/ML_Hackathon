import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Results from evaluate.py
data = {
    'Model': ['Baseline CNN', 'Improved UNet', 'Transformer'],
    'Average PSNR (dB)': [11.20, 12.99, 11.19]
}

df = pd.DataFrame(data)

# Set the theme for the plot
sns.set_theme(style="whitegrid")

# Create the bar chart
plt.figure(figsize=(10, 6))
barplot = sns.barplot(x='Model', y='Average PSNR (dB)', data=df, palette='viridis')

# Add titles and labels
plt.title('Comparison of Image Dehazing Models (PSNR)', fontsize=16)
plt.ylabel('Average PSNR (dB)', fontsize=12)
plt.xlabel('Model Architecture', fontsize=12)

# Add value labels on top of the bars
for index, row in df.iterrows():
    barplot.text(index, row['Average PSNR (dB)'] + 0.1, f'{row["Average PSNR (dB)"]:.2f}', color='black', ha="center", fontsize=10)

# Benchmark results from benchmark.py
benchmark_data = {
    'Model': ['Baseline CNN', 'Improved UNet', 'Transformer'],
    'Avg Batch Time (s)': [3.70, 20.99, 2.33]
}

df_bench = pd.DataFrame(benchmark_data)

# Create the benchmark bar chart
plt.figure(figsize=(10, 6))
barplot_bench = sns.barplot(x='Model', y='Avg Batch Time (s)', data=df_bench, hue='Model', palette='magma', legend=False)

# Add titles and labels
plt.title('Benchmark: Average Batch Training Time (Lower is Better)', fontsize=16)
plt.ylabel('Avg Time per Batch (s)', fontsize=12)
plt.xlabel('Model Architecture', fontsize=12)

# Add value labels on top of the bars
for index, row in df_bench.iterrows():
    barplot_bench.text(index, row['Avg Batch Time (s)'] + 0.2, f'{row["Avg Batch Time (s)"]:.2f}s', color='black', ha="center", fontsize=10)

# Save the plot
output_bench_path = 'output/model_benchmark_time.png'
plt.savefig(output_bench_path, dpi=300, bbox_inches='tight')
print(f"Benchmark graph saved as {output_bench_path}")
