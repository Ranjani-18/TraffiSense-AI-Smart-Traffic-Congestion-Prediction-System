import os
import sys
import subprocess
import shutil

def run_cmd(cmd, check=True):
    print(f"\n> Running: {' '.join(cmd)}")
    try:
        # Run command and let output stream to console so the user can interact (e.g. for GitHub login)
        result = subprocess.run(cmd, check=check, shell=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error executing command: {e}")
        return False
    except FileNotFoundError:
        print("Error: Git command not found. Please install Git and try again.")
        return False

def main():
    print("====================================================")
    print("   TraffiSense AI Git Push Helper Script")
    print("====================================================")
    
    # 1. Check if git is installed
    try:
        subprocess.run(["git", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        print("\n[!] Error: 'git' is not installed or not in your system PATH.")
        print("Please download and install Git from: https://git-scm.com/downloads")
        input("\nPress Enter to exit...")
        sys.exit(1)
        
    # 2. Check if git repository is initialized
    if not os.path.exists(".git"):
        print("\n[*] Initializing a new Git repository...")
        if not run_cmd(["git", "init"]):
            print("Failed to initialize git repository.")
            input("\nPress Enter to exit...")
            sys.exit(1)
    else:
        print("\n[*] Existing Git repository detected.")

    # 3. Add files (excluding .gitignore files)
    print("\n[*] Adding files to Git staging area...")
    run_cmd(["git", "add", "."])

    # 4. Commit files
    print("\n[*] Committing files...")
    # Check if there is anything to commit
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    if status.stdout.strip():
        run_cmd(["git", "commit", "-m", "Initial commit"])
    else:
        print("Nothing to commit, working tree clean.")

    # 5. Set remote origin
    repo_url = "https://github.com/Ranjani-18/TraffiSense-AI-Smart-Traffic-Congestion-Prediction-System.git"
    print(f"\n[*] Configuring remote URL: {repo_url}")
    
    # Check if remote already exists
    remotes = subprocess.run(["git", "remote"], capture_output=True, text=True).stdout.strip().split()
    if "origin" in remotes:
        run_cmd(["git", "remote", "set-url", "origin", repo_url])
    else:
        run_cmd(["git", "remote", "add", "origin", repo_url])

    # 6. Push to main branch
    print("\n[*] Setting branch to 'main' and pushing to GitHub...")
    run_cmd(["git", "branch", "-M", "main"])
    
    # Push command
    success = run_cmd(["git", "push", "-u", "origin", "main"], check=False)
    
    if success:
        print("\n====================================================")
        print("🎉 SUCCESS! Project successfully pushed to GitHub!")
        print(f"Repository: {repo_url}")
        print("====================================================")
    else:
        print("\n====================================================")
        print("❌ Push failed or authentication is required.")
        print("If Git requested authentication, please follow the prompts.")
        print("If you haven't authenticated with GitHub on this machine yet:")
        print("  1. Make sure you are logged in to GitHub.")
        print("  2. Create a Personal Access Token (PAT) if password login fails.")
        print("  3. Or run 'gh auth login' if you have the GitHub CLI installed.")
        print("====================================================")
        
    input("\nPress Enter to exit...")

if __name__ == "__main__":
    main()
