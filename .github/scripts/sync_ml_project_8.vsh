#!/usr/bin/env -S v run

// Sync GitHub org project #1 (Vlang ML Roadmap) in vlang-science with issue open/closed state.
// Requires: gh auth with scopes read:project, project

import os
import x.json2

const owner = 'vlang-science'
const project_number = 1
const project_id = 'PVT_kwDOFdXITc4BvKR5'
const status_field = 'PVTSSF_lADOFdXITc4BvKR5zhtLiwA'
const done_id = '98236657'
const in_progress_id = '47fc9ee4'
const todo_id = 'f75ad846'
const in_progress_issues = ['vlang-science/vtl#63']

fn run_checked(args []string) string {
	res := os.exec(args)
	if res.exit_code != 0 {
		eprintln('command failed (${res.exit_code}): ${args.join(' ')}\n${res.output}')
		exit(res.exit_code)
	}
	return res.output
}

fn edit_status(item_id string, option_id string) {
	run_checked([
		'gh',
		'project',
		'item-edit',
		'--id',
		item_id,
		'--project-id',
		project_id,
		'--field-id',
		status_field,
		'--single-select-option-id',
		option_id,
	])
}

fn main() {
	println('Fetching project ${project_number} items for ${owner}...')
	mut all_nodes := []json2.Any{}
	mut cursor := ''

	for {
		after_arg := if cursor == '' { '' } else { ', after: "${cursor}"' }
		query := '
		query {
			organization(login: "${owner}") {
				projectV2(number: ${project_number}) {
					items(first: 100${after_arg}) {
						pageInfo { hasNextPage endCursor }
						nodes {
							id
							content {
								... on Issue {
									number
									state
									repository { nameWithOwner }
								}
							}
						}
					}
				}
			}
		}'
		raw := run_checked(['gh', 'api', 'graphql', '-f', 'query=${query}'])
		decoded := json2.decode[json2.Any](raw) or {
			eprintln('failed to parse graphql response: ${err}')
			exit(1)
		}
		items := decoded.as_map()['data'] or { break }.as_map()['organization'] or { break }.as_map()['projectV2'] or {
			break
		}.as_map()['items'] or { break }.as_map()
		nodes := (items['nodes'] or { json2.Any([]json2.Any{}) }).as_array()
		all_nodes << nodes
		page_info := (items['pageInfo'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		has_next := page_info['hasNextPage'] or { json2.Any(false) }
		if !(has_next is bool && has_next) {
			break
		}
		cursor = (page_info['endCursor'] or { json2.null }).str()
		if cursor == '' {
			break
		}
	}

	mut count_done := 0
	mut count_ip := 0
	mut count_todo := 0
	for node in all_nodes {
		nmap := node.as_map()
		item_id := (nmap['id'] or { json2.null }).str()
		content := (nmap['content'] or { json2.null }).as_map()
		num_val := content['number'] or { json2.null }
		if num_val is json2.Null {
			continue
		}
		num := num_val.int()
		state := (content['state'] or { json2.null }).str()
		repo := (content['repository'] or { json2.null }.as_map()['nameWithOwner'] or { json2.null }).str()
		if item_id == '' || repo == '' || num == 0 {
			continue
		}
		key := '${repo}#${num}'
		if state == 'CLOSED' {
			edit_status(item_id, done_id)
			println('Done: ${key}')
			count_done++
		} else if key in in_progress_issues {
			edit_status(item_id, in_progress_id)
			println('In Progress: ${key}')
			count_ip++
		} else {
			edit_status(item_id, todo_id)
			count_todo++
		}
	}
	println('Updated: ${count_done} -> Done, ${count_ip} -> In Progress, ${count_todo} -> Todo')
}
