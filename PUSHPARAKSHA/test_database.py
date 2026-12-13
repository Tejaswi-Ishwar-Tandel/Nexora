from database import (
    create_table,
    save_analysis,
    get_all_analyses
)

# Create database table
create_table()

print("Database table created successfully!")

# Insert sample flower analysis
save_analysis(
    flower_type="Rose",
    health_status="Defective",
    defect_percent=18,
    grade="B",
    language="en"
)

print("Flower analysis saved successfully!")

# Display saved records
records = get_all_analyses()

print("\nFlower Analysis History:")

for record in records:
    print(record)