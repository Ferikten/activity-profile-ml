const $ = s => document.querySelector(s);
const field = $('input[type=file]');
const form = $('#upload');
const button = $('button');
field.addEventListener('change', () => {
  const file = field.files[0];
  $('#filename').textContent = file ? file.name : 'Выберите файл или перетащите сюда';
  $('#status').textContent = file ? 'Файл выбран. Можно получить прогноз.' : 'CSV в кодировке UTF-8, до 5 МБ';
  $('#drop').classList.toggle('ready', !!file);
  $('.icon').textContent = file ? '✓' : '↑';
  $('#error').textContent = '';
  button.disabled = !file;
});
form.addEventListener('submit',async e => {
  e.preventDefault();
  button.disabled = true;
  $('#error').textContent = '';
  try {
    const response = await fetch('/predict',{method:'POST',body:new FormData(form)});
    const csv = await response.text();
    if (!response.ok) throw new Error(csv);
    const lines = csv.trim().split(/\r?\n/).slice(1);
    // В допустимых идентификаторах и четырёх именах классов нет запятых.
    const tbody = $('tbody');
    tbody.replaceChildren();
    for (const line of lines.slice(0,100)) {
      const row = tbody.insertRow();
      for (const value of line.split(',')) row.insertCell().textContent = value;
    }
    $('#total').textContent = 'Обработано записей — ' + lines.length + (lines.length > 100 ? '. В таблице первые 100. В файле все ответы.' : '.');
    $('#download').href = URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
    $('#formView').hidden = true;
    $('#result').hidden = false;
    window.scrollTo(0,0);
  } catch (err) {
    $('#error').textContent = err.message;
  } finally { button.disabled = false; }
});
