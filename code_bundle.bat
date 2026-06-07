$output = "all_code.txt"

Get-ChildItem -Recurse -Filter "*.py" |
ForEach-Object {
    Add-Content $output "FILE: $($_.FullName)"
    Get-Content $_.FullName | Add-Content $output
}