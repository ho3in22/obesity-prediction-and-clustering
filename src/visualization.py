import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import plot_tree


def plot_histograms(data):
    """
    Plot histograms for all numerical features.
    """

    numerical_features = data.select_dtypes(
        include=["float64", "int64", "bool"]
    ).columns

    data[numerical_features].hist(
        bins=30,
        figsize=(12, 8)
    )

    plt.suptitle("Histograms of Numerical Features")
    plt.tight_layout()
    plt.show()


def plot_boxplots(data):
    """
    Plot boxplots for numerical features.
    """

    numerical_features = data.select_dtypes(
        include=["float64", "int64"]
    ).columns

    plt.figure(figsize=(12, 6))

    sns.boxplot(data=data[numerical_features])

    plt.xticks(rotation=45)
    plt.title("Boxplots of Numerical Features")

    plt.tight_layout()
    plt.show()


def plot_scatter(data):
    """
    Scatter plot between Height and Weight.
    """

    if "Height" in data.columns and "Weight" in data.columns:

        plt.figure(figsize=(8, 6))

        if "NObeyesdad" in data.columns:

            sns.scatterplot(
                data=data,
                x="Weight",
                y="Height",
                hue="NObeyesdad"
            )

        else:

            sns.scatterplot(
                data=data,
                x="Weight",
                y="Height"
            )

        plt.title("Weight vs Height")

        plt.tight_layout()
        plt.show()


def plot_heatmap(data):
    """
    Correlation heatmap.
    """

    numerical_features = data.select_dtypes(
        include=["float64", "int64", "bool"]
    ).columns

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        data[numerical_features].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm"
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()
    plt.show()


def plot_decision_tree(model, feature_names):
    """
    Plot trained decision tree.
    """

    plt.figure(figsize=(18, 10))

    plot_tree(
        model,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        fontsize=8
    )

    plt.title("Decision Tree Visualization")

    plt.show()


def plot_all(data):
    """
    Execute all visualization functions.
    """

    print("=" * 50)
    print("Generating Visualizations...")
    print("=" * 50)

    plot_histograms(data)

    plot_boxplots(data)

    plot_scatter(data)

    plot_heatmap(data)