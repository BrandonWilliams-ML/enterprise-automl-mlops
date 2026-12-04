"""Optional Spark CSV reader; Spark is not required for the local reference workflow."""
from pyspark.sql import SparkSession


def load_big_data(path: str, app_name: str = "EnterpriseAutoML"):
    spark = SparkSession.builder.appName(app_name).getOrCreate()
    return spark.read.option("header", True).option("inferSchema", True).csv(path)
