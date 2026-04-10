from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

# Start Spark session
spark = SparkSession.builder \
    .appName("CustomerChurnBigData") \
    .getOrCreate()

# Load data
df = spark.read.csv("data/churn.csv", header=True, inferSchema=True)

# Drop customerID
df = df.drop("customerID")

# Handle TotalCharges nulls
df = df.withColumn(
    "TotalCharges",
    when(col("TotalCharges").isNull(), 0).otherwise(col("TotalCharges"))
)

# Convert Churn to numeric
df = df.withColumn(
    "Churn",
    when(col("Churn") == "Yes", 1).otherwise(0)
)

# Save processed data
df.write.mode("overwrite").csv("data/processed_churn", header=True)

spark.stop()
print("✅ Spark preprocessing completed")
