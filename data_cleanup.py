import pandas as pd

# define function to cleanup data
def data_cleanup(data):
    # Drop rows with any missing values
    data = data.dropna()
    # Remove duplicate rows based on user_id column
    data = data.drop_duplicates(subset='userid')
   
    # Convert user_id and version to string
    data['userid'] = data['userid'].astype(str)
    data['version'] = data['version'].astype(str)

    # Convert numeric cols to int
    data['sum_gamerounds'] = data['sum_gamerounds'].astype(int)
    data['retention_1'] = data['retention_1'].astype(int)
    data['retention_7'] = data['retention_7'].astype(int)
    return data








