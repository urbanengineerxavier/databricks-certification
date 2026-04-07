# Databricks notebook source
# MAGIC %run ../Includes/Classroom-Setup-Common

# COMMAND ----------

# MAGIC %sql
# MAGIC DROP FUNCTION IF EXISTS avg_neigh_price;
# MAGIC DROP FUNCTION IF EXISTS airbnb_posting_info;