import json

def merge_decision_tree_sections(json_file, output_file):
    """Merges multiple sections of a decision tree JSON into a single `nodes` list 
    and connects them sequentially."""

    # Load the JSON file
    with open(json_file, "r") as file:
        decision_tree_data = json.load(file)

    # Extract section names in sorted order
    section_names = decision_tree_data.keys()

    # Collect all nodes into a single list
    all_nodes = []

    for section in section_names:
        nodes = decision_tree_data[section].get("nodes", [])
        all_nodes.extend(nodes)

    # Connect last node of each section to the first node of the next section
    for i in range(len(all_nodes) - 1):  # Loop through all nodes except the last
        current_node = all_nodes[i]
        next_node = all_nodes[i + 1]

        if current_node["no_node"] in ["End of Decision Tree", None]:
            current_node["no_node"] = next_node["name"]  # Link to next node

    # Convert to the final structure
    merged_tree = {"nodes": all_nodes}

    # Save the merged JSON back to a file
    with open(output_file, "w") as file:
        json.dump(merged_tree, file, indent=2)

    print(f"Decision tree fully merged and saved to '{output_file}'")

merge_decision_tree_sections("decision_trees_output_full.json", "merged_decision_tree.json")
