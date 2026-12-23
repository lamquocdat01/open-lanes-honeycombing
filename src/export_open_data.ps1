# Export the tables of the open Access file (doi 10.5281/zenodo.18229758, CC BY 4.0) to CSV. Needs the 64-bit Microsoft Access ODBC driver.
param([string]$Db, [string]$Out)
$c = New-Object System.Data.Odbc.OdbcConnection("Driver={Microsoft Access Driver (*.mdb, *.accdb)};Dbq=$Db;ReadOnly=1;"); $c.Open(); New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($n in 'Q','D','P','h_LAST') { $k = $c.CreateCommand(); $k.CommandText = "SELECT * FROM [$n]"; $a = New-Object System.Data.Odbc.OdbcDataAdapter($k); $t = New-Object System.Data.DataTable; [void]$a.Fill($t); $t | Export-Csv "$Out\$n.csv" -NoTypeInformation -Encoding utf8 }
$c.Close()
