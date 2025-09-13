import csv

books = open("books.csv")

with books as file:
    total_linhas = sum(1 for line in file)
print(f"Total de linhas no arquivo: {total_linhas}")
